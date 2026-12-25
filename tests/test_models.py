import copy

import pytest
import torch

from moeddi.models.networks import (
    LoopedMoEDDI,
    MLPClassifier,
    MoEDDI,
    ResidualMLPDDI,
    TDDINumericalMLP,
    count_parameters,
    shuffled_family_indices,
)


def test_baseline_forward_shape():
    model = MLPClassifier(12, 5, hidden_dims=[8])
    assert model(torch.randn(4, 12)).shape == (4, 5)


def test_tddi_numerical_path_matches_released_active_head():
    model = TDDINumericalMLP(3780, 178)
    linear_shapes = [
        tuple(module.weight.shape)
        for module in model.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    assert linear_shapes == [(7560, 3780), (7560, 7560), (178, 7560)]
    assert count_parameters(model)["trainable"] == 87_098_938


def test_moeddi_forward_backward_and_router_normalization():
    model = MoEDDI(
        12,
        5,
        {
            "PEOE_VSA": (0, 1, 2, 3),
            "MR_VSA": (3, 4, 5, 6),
            "MTPSA": (7, 8),
        },
        expert_hidden_dim=8,
        expert_dim=6,
        router_hidden_dim=5,
        router_top_k=2,
        use_shared_trunk=True,
        shared_trunk_hidden_dim=9,
        classifier_hidden_dim=7,
    )
    output = model(torch.randn(4, 12))
    assert output.logits.shape == (4, 5)
    assert output.router_probabilities.shape == (4, 4)
    torch.testing.assert_close(
        output.router_probabilities.sum(dim=1),
        torch.ones(4),
    )
    assert torch.all((output.router_probabilities > 0).sum(dim=1) == 2)
    (output.logits.mean() + output.balance_loss + output.router_z_loss).backward()
    assert model.shared_trunk[1].weight.grad is not None

    restored = copy.deepcopy(model).eval()
    restored.load_state_dict(model.state_dict())
    inputs = torch.randn(3, 12)
    model.eval()
    torch.testing.assert_close(model(inputs).logits, restored(inputs).logits)


def test_tddi_residual_hybrid_starts_from_exact_global_predictions():
    torch.manual_seed(7)
    baseline = TDDINumericalMLP(12, 5, hidden_multipliers=[2, 2]).eval()
    hybrid = MoEDDI(
        12,
        5,
        {
            "PEOE_VSA": (0, 1, 2, 3),
            "MR_VSA": (4, 5, 6, 7),
            "MTPSA": (8, 9, 10, 11),
        },
        expert_hidden_dim=8,
        expert_dim=6,
        router_hidden_dim=5,
        router_top_k=None,
        include_generalist=False,
        use_tddi_backbone=True,
        tddi_hidden_multipliers=[2, 2],
        zero_init_moe_residual=True,
        classifier_hidden_dim=7,
        classifier_dropout=0.0,
    ).eval()
    hybrid.load_tddi_state_dict(baseline.state_dict())
    inputs = torch.randn(4, 12)

    assert torch.equal(hybrid(inputs).logits, baseline(inputs))
    hybrid.set_tddi_trainable(False)
    assert not hybrid.tddi_classifier.weight.requires_grad
    hybrid.set_tddi_trainable(True)
    assert hybrid.tddi_classifier.weight.requires_grad


FAMILIES = {
    "PEOE_VSA": (0, 1, 2, 3),
    "MR_VSA": (3, 4, 5, 6),
    "MTPSA": (7, 8, 9, 10, 11),
}


def _looped(**overrides):
    options = dict(
        model_dim=16,
        num_heads=2,
        ffn_hidden_dim=12,
        num_experts=4,
        router_top_k=2,
        loops=3,
        dropout=0.0,
    )
    options.update(overrides)
    return LoopedMoEDDI(12, 5, FAMILIES, **options)


def test_looped_moe_shapes_backward_and_top_k_routing():
    model = _looped()
    output = model(torch.randn(4, 12))
    assert output.logits.shape == (4, 5)
    assert output.router_probabilities.shape == (4, 4)
    torch.testing.assert_close(output.router_probabilities.sum(dim=1), torch.ones(4))
    by_loop = model.router_probabilities_by_loop(torch.randn(4, 12))
    assert by_loop.shape == (4, 3, 4)
    (output.logits.mean() + output.balance_loss + output.router_z_loss).backward()
    assert model.blocks[0].attention.in_proj_weight.grad is not None
    assert model.loop_embedding.grad is not None


def test_looped_moe_weight_sharing_controls_parameter_count():
    shared = count_parameters(_looped(loops=4, share_weights=True))["total"]
    one_loop = count_parameters(_looped(loops=1, share_weights=True))["total"]
    untied = count_parameters(_looped(loops=4, share_weights=False))["total"]
    # Only the 4 tiny loop embeddings differ between K=1 and K=4 when shared.
    assert shared - one_loop == 3 * 16
    assert untied > shared


def test_looped_moe_serialization_and_deterministic_inference():
    torch.manual_seed(3)
    model = _looped().eval()
    restored = _looped().eval()
    restored.load_state_dict(model.state_dict())
    inputs = torch.randn(3, 12)
    torch.testing.assert_close(model(inputs).logits, restored(inputs).logits)
    torch.testing.assert_close(model(inputs).logits, model(inputs).logits)


def test_looped_moe_tddi_residual_starts_from_exact_global_predictions():
    torch.manual_seed(7)
    baseline = TDDINumericalMLP(12, 5, hidden_multipliers=[2, 2]).eval()
    hybrid = _looped(use_tddi_backbone=True, zero_init_moe_residual=True).eval()
    hybrid.load_tddi_state_dict(baseline.state_dict())
    inputs = torch.randn(4, 12)
    assert torch.equal(hybrid(inputs).logits, baseline(inputs))


def test_uniform_router_control_ignores_the_router():
    model = MoEDDI(
        12,
        5,
        FAMILIES,
        expert_hidden_dim=8,
        expert_dim=6,
        router_hidden_dim=5,
        router_top_k=2,
        include_generalist=False,
        router_mode="uniform",
        classifier_hidden_dim=7,
    )
    output = model(torch.randn(4, 12))
    torch.testing.assert_close(output.router_probabilities, torch.full((4, 3), 1 / 3))


def test_shuffled_family_control_keeps_sizes_but_changes_membership():
    shuffled = shuffled_family_indices(FAMILIES, 12, seed=1)
    assert {name: len(values) for name, values in shuffled.items()} == {
        name: len(values) for name, values in FAMILIES.items()
    }
    assert shuffled != FAMILIES
    assert shuffled == shuffled_family_indices(FAMILIES, 12, seed=1)


def test_residual_mlp_control_starts_from_exact_global_predictions_and_trains():
    torch.manual_seed(5)
    baseline = TDDINumericalMLP(12, 5, hidden_multipliers=[2, 2]).eval()
    control = ResidualMLPDDI(12, 5, hidden_dim=9, dropout=0.0).eval()
    control.load_tddi_state_dict(baseline.state_dict())
    inputs = torch.randn(4, 12)
    assert torch.equal(control(inputs).logits, baseline(inputs))
    control.train()
    control(inputs).logits.mean().backward()
    assert control.residual[1].weight.grad is not None


def test_backbone_only_control_is_the_tddi_path_and_nothing_else():
    torch.manual_seed(6)
    baseline = TDDINumericalMLP(12, 5, hidden_multipliers=[2, 2]).eval()
    control = ResidualMLPDDI(12, 5, hidden_dim=0).eval()
    control.load_tddi_state_dict(baseline.state_dict())
    inputs = torch.randn(4, 12)
    output = control(inputs)
    assert torch.equal(output.logits, baseline(inputs))
    # one set of logits: the engine adds no auxiliary term for this control
    assert output.auxiliary_logits is None and output.global_logits is None
    assert count_parameters(control)["total"] == count_parameters(baseline)["total"]
    assert {id(p) for p in control.parameters()} == {id(p) for p in control.tddi_parameters()}
    control.train()
    control(inputs).logits.mean().backward()
    assert control.tddi_classifier.weight.grad is not None
    with pytest.raises(ValueError, match="hidden_dim"):
        ResidualMLPDDI(12, 5, hidden_dim=-1)
