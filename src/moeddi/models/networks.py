from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from moeddi.core.schema import DatasetSchema


def activation_layer(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


class MLPClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: list[int] | tuple[int, ...] = (),
        *,
        activation: str = "relu",
        dropout: float = 0.0,
        layer_norm: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        if layer_norm:
            layers.append(nn.LayerNorm(input_dim))
        previous = input_dim
        for hidden in hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous, hidden),
                    activation_layer(activation),
                    nn.Dropout(dropout),
                ]
            )
            previous = hidden
        layers.append(nn.Linear(previous, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class TDDINumericalMLP(MLPClassifier):
    """Numerical-only path of the released T-DDI TabTransformer.

    T-DDI has no categorical columns, so its transformer branch is never used.
    With ``mlp_hidden_mults=(2, 2)``, the active prediction path is a LayerNorm
    followed by ``D -> 2D -> 2D -> C`` linear layers with ReLU activations.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        *,
        hidden_multipliers: list[int] | tuple[int, ...] = (2, 2),
    ) -> None:
        if not hidden_multipliers or any(value < 1 for value in hidden_multipliers):
            raise ValueError("hidden_multipliers must contain positive integers")
        super().__init__(
            input_dim,
            num_classes,
            hidden_dims=[input_dim * value for value in hidden_multipliers],
            activation="relu",
            dropout=0.0,
            layer_norm=True,
        )


@dataclass
class ModelOutput:
    logits: torch.Tensor
    balance_loss: torch.Tensor
    router_z_loss: torch.Tensor
    router_probabilities: torch.Tensor
    auxiliary_logits: torch.Tensor | None = None
    global_logits: torch.Tensor | None = None


class FamilyExpert(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.GELU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class MoEDDI(nn.Module):
    """Feature-family experts with per-sample top-k routing."""

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        family_indices: dict[str, tuple[int, ...]],
        *,
        expert_hidden_dim: int = 512,
        expert_dim: int = 256,
        expert_dropout: float = 0.15,
        router_hidden_dim: int = 128,
        router_top_k: int | None = 2,
        include_generalist: bool = True,
        use_shared_trunk: bool = False,
        shared_trunk_hidden_dim: int = 512,
        use_tddi_backbone: bool = False,
        tddi_hidden_multipliers: list[int] | tuple[int, ...] = (2, 2),
        zero_init_moe_residual: bool = True,
        router_log_statistics: bool = False,
        classifier_hidden_dim: int = 512,
        classifier_dropout: float = 0.2,
        router_mode: str = "learned",
    ) -> None:
        super().__init__()
        if router_mode not in {"learned", "uniform"}:
            raise ValueError("router_mode must be 'learned' or 'uniform'")
        # "uniform" is a control: every expert gets weight 1/E for every sample,
        # so any gain over it cannot come from the routing decisions.
        self.router_mode = router_mode
        filtered = {name: values for name, values in family_indices.items() if values}
        if include_generalist:
            filtered["Generalist"] = tuple(range(num_features))
        if len(filtered) < 2:
            raise ValueError("MoEDDI requires at least two non-empty experts")

        self.family_names = tuple(filtered)
        self.router_top_k = router_top_k
        self.router_log_statistics = router_log_statistics
        self.experts = nn.ModuleDict()
        for family, indices in filtered.items():
            buffer_name = f"indices_{len(self.experts)}"
            self.register_buffer(buffer_name, torch.tensor(indices, dtype=torch.long))
            self.experts[family] = FamilyExpert(
                len(indices), expert_hidden_dim, expert_dim, expert_dropout
            )

        router_input_dim = 2 * len(self.family_names)
        self.router = nn.Sequential(
            nn.LayerNorm(router_input_dim),
            nn.Linear(router_input_dim, router_hidden_dim),
            nn.GELU(),
            nn.Linear(router_hidden_dim, len(self.family_names)),
        )
        if use_shared_trunk and use_tddi_backbone:
            raise ValueError("use_shared_trunk and use_tddi_backbone are mutually exclusive")
        self.shared_trunk = None
        self.tddi_backbone = None
        self.tddi_projection = None
        self.tddi_classifier = None
        classifier_input_dim = expert_dim
        if use_shared_trunk:
            # T-DDI's strongest inductive bias is an always-on global numerical
            # path. It complements family experts by retaining interactions
            # spanning descriptors that the router would otherwise suppress.
            self.shared_trunk = nn.Sequential(
                nn.LayerNorm(num_features),
                nn.Linear(num_features, shared_trunk_hidden_dim),
                nn.GELU(),
                nn.Dropout(expert_dropout),
                nn.Linear(shared_trunk_hidden_dim, expert_dim),
                nn.GELU(),
            )
            classifier_input_dim += expert_dim
        if use_tddi_backbone:
            if not tddi_hidden_multipliers or any(
                value < 1 for value in tddi_hidden_multipliers
            ):
                raise ValueError("tddi_hidden_multipliers must contain positive integers")
            backbone_layers: list[nn.Module] = [nn.LayerNorm(num_features)]
            previous = num_features
            for multiplier in tddi_hidden_multipliers:
                hidden = num_features * multiplier
                backbone_layers.extend([nn.Linear(previous, hidden), nn.ReLU()])
                previous = hidden
            self.tddi_backbone = nn.Sequential(*backbone_layers)
            self.tddi_projection = nn.Sequential(
                nn.Linear(previous, expert_dim),
                nn.GELU(),
            )
            self.tddi_classifier = nn.Linear(previous, num_classes)
            classifier_input_dim += expert_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_input_dim),
            nn.Linear(classifier_input_dim, classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(classifier_hidden_dim, num_classes),
        )
        if use_tddi_backbone and zero_init_moe_residual:
            final_layer = self.classifier[-1]
            nn.init.zeros_(final_layer.weight)
            nn.init.zeros_(final_layer.bias)

    def _indices(self, expert_index: int) -> torch.Tensor:
        return getattr(self, f"indices_{expert_index}")

    def load_tddi_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Initialize the global path from a TDDINumericalMLP checkpoint."""
        if self.tddi_backbone is None or self.tddi_classifier is None:
            raise ValueError("This MoEDDI instance has no T-DDI backbone")
        source_linear_prefixes = sorted(
            {
                ".".join(key.split(".")[:2])
                for key, value in state_dict.items()
                if key.startswith("network.") and key.endswith(".weight") and value.ndim == 2
            },
            key=lambda value: int(value.split(".")[1]),
        )
        target_linears = [
            module for module in self.tddi_backbone if isinstance(module, nn.Linear)
        ] + [self.tddi_classifier]
        if len(source_linear_prefixes) != len(target_linears):
            raise ValueError("T-DDI checkpoint depth does not match the configured backbone")
        try:
            with torch.no_grad():
                self.tddi_backbone[0].weight.copy_(state_dict["network.0.weight"])
                self.tddi_backbone[0].bias.copy_(state_dict["network.0.bias"])
                for prefix, target in zip(
                    source_linear_prefixes, target_linears, strict=True
                ):
                    target.weight.copy_(state_dict[f"{prefix}.weight"])
                    target.bias.copy_(state_dict[f"{prefix}.bias"])
        except (KeyError, RuntimeError) as error:
            raise ValueError("T-DDI checkpoint tensors do not match the global backbone") from error

    def set_tddi_trainable(self, trainable: bool) -> None:
        if self.tddi_backbone is None or self.tddi_classifier is None:
            return
        modules = (self.tddi_backbone, self.tddi_classifier)
        for module in modules:
            for parameter in module.parameters():
                parameter.requires_grad_(trainable)

    def tddi_parameters(self):
        if self.tddi_backbone is None or self.tddi_classifier is None:
            return iter(())
        return iter((*self.tddi_backbone.parameters(), *self.tddi_classifier.parameters()))

    def forward(self, inputs: torch.Tensor) -> ModelOutput:
        expert_outputs = []
        router_statistics = []
        for index, family in enumerate(self.family_names):
            selected = torch.index_select(inputs, 1, self._indices(index))
            expert_outputs.append(self.experts[family](selected))
            selected_mean = selected.mean(dim=1)
            selected_rms = selected.square().mean(dim=1).sqrt()
            if self.router_log_statistics:
                selected_mean = selected_mean.sign() * torch.log1p(selected_mean.abs())
                selected_rms = torch.log1p(selected_rms)
            router_statistics.extend([selected_mean, selected_rms])

        router_inputs = torch.stack(router_statistics, dim=1)
        router_logits = self.router(router_inputs)
        if self.router_mode == "uniform":
            router_logits = torch.zeros_like(router_logits)
        dense_probabilities = torch.softmax(router_logits, dim=-1)
        probabilities = dense_probabilities
        if (
            self.router_mode == "learned"
            and self.router_top_k is not None
            and self.router_top_k < len(self.family_names)
        ):
            if self.router_top_k < 1:
                raise ValueError("router_top_k must be positive or null")
            top_values, top_indices = torch.topk(router_logits, self.router_top_k, dim=-1)
            sparse_logits = torch.full_like(router_logits, float("-inf"))
            sparse_logits.scatter_(1, top_indices, top_values)
            probabilities = torch.softmax(sparse_logits, dim=-1)

        stacked = torch.stack(expert_outputs, dim=1)
        mixture = torch.sum(stacked * probabilities.unsqueeze(-1), dim=1)
        classifier_inputs = mixture
        tddi_logits = None
        if self.shared_trunk is not None:
            classifier_inputs = torch.cat((mixture, self.shared_trunk(inputs)), dim=-1)
        if self.tddi_backbone is not None:
            tddi_hidden = self.tddi_backbone(inputs)
            classifier_inputs = torch.cat(
                (mixture, self.tddi_projection(tddi_hidden)), dim=-1
            )
            tddi_logits = self.tddi_classifier(tddi_hidden)
        moe_logits = self.classifier(classifier_inputs)
        logits = moe_logits if tddi_logits is None else tddi_logits + moe_logits
        mean_probability = dense_probabilities.mean(dim=0)
        balance_loss = len(self.family_names) * mean_probability.square().sum() - 1.0
        router_z_loss = torch.logsumexp(router_logits, dim=-1).square().mean()
        return ModelOutput(
            logits=logits,
            balance_loss=balance_loss,
            router_z_loss=router_z_loss,
            router_probabilities=probabilities,
            auxiliary_logits=moe_logits if tddi_logits is not None else None,
            global_logits=tddi_logits,
        )


def shuffled_family_indices(
    family_indices: dict[str, tuple[int, ...]],
    num_features: int,
    seed: int,
) -> dict[str, tuple[int, ...]]:
    """Control: same family names and sizes, but random descriptor membership.

    If MoEDDI's gain comes from the chemically named families, replacing them
    with random subsets of the same sizes should remove it.
    """
    rng = np.random.default_rng(seed)
    return {
        name: tuple(sorted(rng.choice(num_features, size=len(indices), replace=False).tolist()))
        for name, indices in family_indices.items()
    }


class _MoEFeedForward(nn.Module):
    """Token-wise top-k mixture of small feed-forward experts."""

    def __init__(
        self, model_dim: int, hidden_dim: int, num_experts: int, top_k: int | None, dropout: float
    ) -> None:
        super().__init__()
        if top_k is not None and not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and the number of experts")
        self.top_k = top_k
        self.router = nn.Linear(model_dim, num_experts)
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(model_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, model_dim),
            )
            for _ in range(num_experts)
        )

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.router(tokens)
        dense = torch.softmax(logits, dim=-1)
        probabilities = dense
        if self.top_k is not None and self.top_k < logits.shape[-1]:
            values, indices = torch.topk(logits, self.top_k, dim=-1)
            sparse = torch.full_like(logits, float("-inf"))
            sparse.scatter_(-1, indices, values)
            probabilities = torch.softmax(sparse, dim=-1)
        stacked = torch.stack([expert(tokens) for expert in self.experts], dim=-2)
        mixed = torch.sum(stacked * probabilities.unsqueeze(-1), dim=-2)
        return mixed, probabilities, logits


class _LoopBlock(nn.Module):
    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        ffn_hidden_dim: int,
        num_experts: int,
        top_k: int | None,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(model_dim)
        self.attention = nn.MultiheadAttention(
            model_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(model_dim)
        self.ffn = _MoEFeedForward(model_dim, ffn_hidden_dim, num_experts, top_k, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normed = self.attention_norm(tokens)
        attended, _ = self.attention(normed, normed, normed, need_weights=False)
        tokens = tokens + self.dropout(attended)
        mixed, probabilities, logits = self.ffn(self.ffn_norm(tokens))
        return tokens + self.dropout(mixed), probabilities, logits


class LoopedMoEDDI(nn.Module):
    """Looped transformer over descriptor-family tokens with a token-wise MoE FFN.

    Each (possibly overlapping) descriptor family becomes one token. A single
    attention + MoE-FFN block is applied ``loops`` times with shared weights
    (``share_weights=False`` gives the untied control with the same depth). A
    learned loop embedding tells the block which iteration it is in, so the
    router can pick different experts at different iterations. Prediction is
    read from a CLS token. With ``use_tddi_backbone`` the logits are added to a
    T-DDI numerical path as a residual, exactly as in :class:`MoEDDI`.

    This is an unevaluated hypothesis, not a result.
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        family_indices: dict[str, tuple[int, ...]],
        *,
        model_dim: int = 128,
        num_heads: int = 4,
        ffn_hidden_dim: int = 256,
        num_experts: int = 7,
        router_top_k: int | None = 2,
        loops: int = 4,
        share_weights: bool = True,
        dropout: float = 0.1,
        use_tddi_backbone: bool = False,
        tddi_hidden_multipliers: list[int] | tuple[int, ...] = (2, 2),
        zero_init_moe_residual: bool = True,
        classifier_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        filtered = {name: values for name, values in family_indices.items() if values}
        if not filtered:
            raise ValueError("LoopedMoEDDI requires at least one non-empty family")
        if loops < 1:
            raise ValueError("loops must be at least one")
        self.token_names = tuple(filtered)
        self.num_experts = num_experts
        # engine.py reports router utilisation under this attribute name.
        self.family_names = tuple(f"ffn_expert_{index}" for index in range(num_experts))
        self.loops = loops
        self.share_weights = share_weights
        self.token_encoders = nn.ModuleList()
        for index, (_, indices) in enumerate(filtered.items()):
            self.register_buffer(f"indices_{index}", torch.tensor(indices, dtype=torch.long))
            self.token_encoders.append(
                nn.Sequential(
                    nn.LayerNorm(len(indices)),
                    nn.Linear(len(indices), model_dim),
                    nn.GELU(),
                )
            )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, model_dim))
        self.token_embedding = nn.Parameter(torch.zeros(1, len(filtered) + 1, model_dim))
        self.loop_embedding = nn.Parameter(torch.zeros(loops, 1, 1, model_dim))
        nn.init.normal_(self.token_embedding, std=0.02)
        nn.init.normal_(self.loop_embedding, std=0.02)
        block_count = 1 if share_weights else loops
        self.blocks = nn.ModuleList(
            _LoopBlock(model_dim, num_heads, ffn_hidden_dim, num_experts, router_top_k, dropout)
            for _ in range(block_count)
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Dropout(classifier_dropout),
            nn.Linear(model_dim, num_classes),
        )
        self.tddi_backbone = None
        self.tddi_classifier = None
        if use_tddi_backbone:
            layers: list[nn.Module] = [nn.LayerNorm(num_features)]
            previous = num_features
            for multiplier in tddi_hidden_multipliers:
                hidden = num_features * multiplier
                layers.extend([nn.Linear(previous, hidden), nn.ReLU()])
                previous = hidden
            self.tddi_backbone = nn.Sequential(*layers)
            self.tddi_classifier = nn.Linear(previous, num_classes)
            if zero_init_moe_residual:
                nn.init.zeros_(self.readout[-1].weight)
                nn.init.zeros_(self.readout[-1].bias)

    # The T-DDI import/freeze helpers only touch tddi_backbone / tddi_classifier,
    # so MoEDDI's implementations are reused unchanged.
    load_tddi_state_dict = MoEDDI.load_tddi_state_dict
    set_tddi_trainable = MoEDDI.set_tddi_trainable
    tddi_parameters = MoEDDI.tddi_parameters

    def _tokens(self, inputs: torch.Tensor) -> torch.Tensor:
        encoded = [
            encoder(torch.index_select(inputs, 1, getattr(self, f"indices_{index}")))
            for index, encoder in enumerate(self.token_encoders)
        ]
        tokens = torch.stack(encoded, dim=1)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        return torch.cat((cls, tokens), dim=1) + self.token_embedding

    def _run(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        tokens = self._tokens(inputs)
        probabilities: list[torch.Tensor] = []
        router_logits: list[torch.Tensor] = []
        for step in range(self.loops):
            block = self.blocks[0 if self.share_weights else step]
            tokens, step_probabilities, step_logits = block(tokens + self.loop_embedding[step])
            probabilities.append(step_probabilities)
            router_logits.append(step_logits)
        return tokens, probabilities, router_logits

    def router_probabilities_by_loop(self, inputs: torch.Tensor) -> torch.Tensor:
        """(batch, loops, experts) token-averaged routing, for per-loop heatmaps."""
        _, probabilities, _ = self._run(inputs)
        return torch.stack([values.mean(dim=1) for values in probabilities], dim=1)

    def forward(self, inputs: torch.Tensor) -> ModelOutput:
        tokens, probabilities, router_logits = self._run(inputs)
        looped_logits = self.readout(tokens[:, 0])
        tddi_logits = None
        if self.tddi_backbone is not None:
            tddi_logits = self.tddi_classifier(self.tddi_backbone(inputs))
        logits = looped_logits if tddi_logits is None else tddi_logits + looped_logits
        balance_terms = []
        z_terms = []
        for step_logits in router_logits:
            mean_probability = torch.softmax(step_logits, dim=-1).mean(dim=(0, 1))
            balance_terms.append(self.num_experts * mean_probability.square().sum() - 1.0)
            z_terms.append(torch.logsumexp(step_logits, dim=-1).square().mean())
        router = torch.stack([values.mean(dim=1) for values in probabilities], dim=0).mean(dim=0)
        return ModelOutput(
            logits=logits,
            balance_loss=torch.stack(balance_terms).mean(),
            router_z_loss=torch.stack(z_terms).mean(),
            router_probabilities=router,
            auxiliary_logits=looped_logits if tddi_logits is not None else None,
            global_logits=tddi_logits,
        )


class ResidualMLPDDI(nn.Module):
    """Capacity-matched control: T-DDI numerical path plus a plain residual MLP.

    Same logit-sum structure as the MoEDDI hybrid, but the residual branch has no
    families and no router. ``hidden_dim`` is chosen to match MoEDDI's extra
    parameters (about 10.9M for the DDI2025 profile: ~2,750).

    ``hidden_dim=0`` leaves the residual branch out (control ``backbone_only``): the T-DDI
    path alone, trained on with the hybrids' recipe from the same warm start. It shows what
    the extra epochs and the recipe give without a single new weight.
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        *,
        hidden_dim: int = 2750,
        dropout: float = 0.1,
        tddi_hidden_multipliers: list[int] | tuple[int, ...] = (2, 2),
        zero_init_residual: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(num_features)]
        previous = num_features
        for multiplier in tddi_hidden_multipliers:
            hidden = num_features * multiplier
            layers.extend([nn.Linear(previous, hidden), nn.ReLU()])
            previous = hidden
        self.tddi_backbone = nn.Sequential(*layers)
        self.tddi_classifier = nn.Linear(previous, num_classes)
        if hidden_dim < 0:
            raise ValueError("hidden_dim must be zero (no residual branch) or positive")
        self.residual = None
        if hidden_dim > 0:
            self.residual = nn.Sequential(
                nn.LayerNorm(num_features),
                nn.Linear(num_features, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
            if zero_init_residual:
                nn.init.zeros_(self.residual[-1].weight)
                nn.init.zeros_(self.residual[-1].bias)

    load_tddi_state_dict = MoEDDI.load_tddi_state_dict
    set_tddi_trainable = MoEDDI.set_tddi_trainable
    tddi_parameters = MoEDDI.tddi_parameters

    def forward(self, inputs: torch.Tensor) -> ModelOutput:
        global_logits = self.tddi_classifier(self.tddi_backbone(inputs))
        zero = global_logits.new_zeros(())
        no_router = global_logits.new_zeros((inputs.shape[0], 0))
        if self.residual is None:  # one set of logits: no auxiliary terms
            return ModelOutput(
                logits=global_logits,
                balance_loss=zero,
                router_z_loss=zero,
                router_probabilities=no_router,
            )
        residual_logits = self.residual(inputs)
        return ModelOutput(
            logits=global_logits + residual_logits,
            balance_loss=zero,
            router_z_loss=zero,
            router_probabilities=no_router,
            auxiliary_logits=residual_logits,
            global_logits=global_logits,
        )


def build_model(config: dict, schema: DatasetSchema) -> nn.Module:
    model_config = config["model"]
    name = model_config["name"]
    num_classes = config["data"]["num_classes"]
    if name == "linear":
        return MLPClassifier(
            schema.num_features,
            num_classes,
            hidden_dims=(),
            layer_norm=model_config.get("layer_norm", True),
        )
    if name == "tddi_mlp":
        return TDDINumericalMLP(
            schema.num_features,
            num_classes,
            hidden_multipliers=model_config.get("hidden_multipliers", [2, 2]),
        )
    if name == "mlp":
        return MLPClassifier(
            schema.num_features,
            num_classes,
            hidden_dims=model_config.get("hidden_dims", [1024, 512]),
            activation=model_config.get("activation", "relu"),
            dropout=model_config.get("dropout", 0.0),
            layer_norm=model_config.get("layer_norm", True),
        )
    if name == "bishop":
        # Keep the sizeable paper port isolated from the stable baseline/MoE
        # definitions. Importing lazily also avoids a circular model registry.
        from moeddi.models.bishop import BiSHop

        return BiSHop(
            schema.num_features,
            num_classes,
            embedding_dim=model_config.get("embedding_dim", 32),
            output_dim=model_config.get("output_dim", 8),
            patch_dim=model_config.get("patch_dim", 8),
            factor=model_config.get("factor", 8),
            aggregation=model_config.get("aggregation", 4),
            model_dim=model_config.get("model_dim", 128),
            feedforward_dim=model_config.get("feedforward_dim", 256),
            num_heads=model_config.get("num_heads", 4),
            encoder_layers=model_config.get("encoder_layers", 2),
            decoder_layers=model_config.get(
                "decoder_layers", model_config.get("encoder_layers", 2) + 1
            ),
            dropout=model_config.get("dropout", 0.1),
            classifier_hidden_dims=model_config.get(
                "classifier_hidden_dims", [512]
            ),
            classifier_dropout=model_config.get("classifier_dropout", 0.2),
            quantile_sample_size=model_config.get("quantile_sample_size", 2048),
            quantile_max_rows=model_config.get("quantile_max_rows", 100_000),
        )
    if name == "residual_mlp":
        return ResidualMLPDDI(
            schema.num_features,
            num_classes,
            hidden_dim=model_config.get("hidden_dim", 2750),
            dropout=model_config.get("dropout", 0.1),
            tddi_hidden_multipliers=model_config.get("tddi_hidden_multipliers", [2, 2]),
            zero_init_residual=model_config.get("zero_init_residual", True),
        )
    family_indices = schema.family_indices
    family_control = model_config.get("family_control", "named")
    if family_control == "random":
        family_indices = shuffled_family_indices(
            family_indices, schema.num_features, config.get("seed", 0)
        )
    elif family_control != "named":
        raise ValueError("model.family_control must be 'named' or 'random'")
    if name == "looped_moe":
        return LoopedMoEDDI(
            schema.num_features,
            num_classes,
            family_indices,
            model_dim=model_config.get("model_dim", 128),
            num_heads=model_config.get("num_heads", 4),
            ffn_hidden_dim=model_config.get("ffn_hidden_dim", 256),
            num_experts=model_config.get("num_experts", 7),
            router_top_k=model_config.get("router_top_k", 2),
            loops=model_config.get("loops", 4),
            share_weights=model_config.get("share_weights", True),
            dropout=model_config.get("dropout", 0.1),
            use_tddi_backbone=model_config.get("use_tddi_backbone", False),
            tddi_hidden_multipliers=model_config.get("tddi_hidden_multipliers", [2, 2]),
            zero_init_moe_residual=model_config.get("zero_init_moe_residual", True),
            classifier_dropout=model_config.get("classifier_dropout", 0.1),
        )
    if name == "moeddi":
        return MoEDDI(
            schema.num_features,
            num_classes,
            family_indices,
            expert_hidden_dim=model_config.get("expert_hidden_dim", 512),
            expert_dim=model_config.get("expert_dim", 256),
            expert_dropout=model_config.get("expert_dropout", 0.15),
            router_hidden_dim=model_config.get("router_hidden_dim", 128),
            router_top_k=model_config.get("router_top_k", 2),
            include_generalist=model_config.get("include_generalist", True),
            use_shared_trunk=model_config.get("use_shared_trunk", False),
            shared_trunk_hidden_dim=model_config.get("shared_trunk_hidden_dim", 512),
            use_tddi_backbone=model_config.get("use_tddi_backbone", False),
            tddi_hidden_multipliers=model_config.get(
                "tddi_hidden_multipliers", [2, 2]
            ),
            zero_init_moe_residual=model_config.get("zero_init_moe_residual", True),
            router_log_statistics=model_config.get("router_log_statistics", False),
            classifier_hidden_dim=model_config.get("classifier_hidden_dim", 512),
            classifier_dropout=model_config.get("classifier_dropout", 0.2),
            router_mode=model_config.get("router_mode", "learned"),
        )
    raise ValueError(f"Unsupported model: {name}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {"total": total, "trainable": trainable}
