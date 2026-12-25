#!/usr/bin/env bash
# Keep heavy files (data, runs, weights) on a store (RDS mount now, other mounts later) and
# only code + reference docs on the laptop. Every transfer is checksum-verified.
#
#   STORE=/path/to/store bash scripts/sync_store.sh status
#   STORE=...  bash scripts/sync_store.sh push   <kind> [--go]     # copy local -> store
#   STORE=...  bash scripts/sync_store.sh verify <kind>            # re-hash the store copy
#   STORE=...  bash scripts/sync_store.sh pull   <kind> [--go]     # copy store -> local
#   STORE=...  bash scripts/sync_store.sh prune-plan <kind>        # LIST local files that are
#                                                                  # verified on the store
# kinds:  data      $MOEDDI_DATA_DIR (default ./data): raw, standard, standard_pack (everything
#                   except data/README.md). The raw sets that Hugging Face already holds
#                   (raw/DDI2025, raw/DeepDDI, raw/FDA_DDI_92, raw/DATASET_README.md) are NOT
#                   pushed: fetch them onto the store with `python -m moeddi.build.hf_fetch` instead
#                   (see results/data/hf_sources.json). INCLUDE_HF_COPIES=1 pushes them anyway.
#         runs      $MOEDDI_RUNS_DIR (default ./results/runs): logs, predictions, configs (no *.pt)
#         weights   *.pt checkpoints under the runs dir
#                   (runs and weights are not used on RDS since AIDD: toolkitdata train/moeddi/run_gpu.py copies them from the DGX
#                   to <store>/runs/<project>/ and <store>/models/<project>/; use this script for `data` with STORE=<RDS>/Research/AIDD)
# results/*.md|json (summaries, audits) are small and stay in git, not on the store.
# Rules: nothing is transferred without --go (dry run by default); no --delete is ever used;
# nothing is ever removed locally (prune-plan only prints a list for you to approve);
# any STORE path containing "sculptor" (case-insensitive) is refused.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
CMD="${1:-status}"; KIND="${2:-}"; GO="${3:-}"
STORE="${STORE:-}"
if [[ -n "${STORE}" && "$(echo "${STORE}" | tr '[:upper:]' '[:lower:]')" == *sculptor* ]]; then
  echo "refusing: STORE points into a confidential project"; exit 1
fi

local_dir() {
  case "$1" in
    data) echo "${MOEDDI_DATA_DIR:-$ROOT/data}" ;;
    runs|weights) echo "${MOEDDI_RUNS_DIR:-$ROOT/results/runs}" ;;
    *) echo "unknown kind '$1' (data|runs|weights)" >&2; exit 2 ;;
  esac
}
manifest_name() { [[ "$1" == weights ]] && echo SHA256SUMS.weights.txt || echo SHA256SUMS.txt; }
file_list() {  # relative paths, one per line
  local dir; dir="$(local_dir "$1")"
  case "$1" in
    data)
      if [[ "${INCLUDE_HF_COPIES:-0}" == 1 ]]; then
        (cd "$dir" && find . -type f ! -name 'SHA256SUMS*' ! -name README.md ! -name .DS_Store)
      else
        (cd "$dir" && find . -type f ! -name 'SHA256SUMS*' ! -name README.md ! -name .DS_Store \
          ! -path './raw/DDI2025/*' ! -path './raw/DeepDDI/*' ! -path './raw/FDA_DDI_92/*' \
          ! -path './raw/DATASET_README.md')
      fi ;;
    runs)     (cd "$dir" && find . -type f ! -name '*.pt' ! -name 'SHA256SUMS*' ! -name .DS_Store) ;;
    weights)  (cd "$dir" && find . -type f -name '*.pt') ;;
  esac | sed 's|^\./||' | sort
}
need_store() { [[ -n "${STORE}" ]] || { echo "set STORE to the destination folder"; exit 1; }; }
hash_list() {  # stdin: relative paths; cwd: base dir -> "hash  path" lines
  tr '\n' '\0' | xargs -0 shasum -a 256
}

case "${CMD}" in
  status)
    for k in data runs weights; do
      d="$(local_dir "$k")"; n="$(file_list "$k" | wc -l | tr -d ' ')"
      size="$(du -sh "$d" 2>/dev/null | cut -f1)"
      printf '%-9s %s  (%s files, %s)\n' "$k" "$d" "$n" "${size:-0}"
      if [[ -n "${STORE}" && -f "${STORE}/$k/$(manifest_name "$k")" ]]; then
        echo "          store manifest present"
      fi
    done
    exit 0 ;;
  push|pull|verify|prune-plan)
    [[ -n "${KIND}" ]] || { echo "give a kind"; exit 2; }
    need_store
    dir="$(local_dir "${KIND}")"; remote="${STORE}/${KIND}"; man="$(manifest_name "${KIND}")"
    ;;
  *) sed -n 2,19p "$0"; exit 2 ;;
esac

if [[ "${CMD}" == push ]]; then
  echo "local : ${dir}"; echo "store : ${remote}"; df -h "${STORE}" | tail -1
  list="$(mktemp)"; file_list "${KIND}" > "${list}"
  echo "$(wc -l < "${list}" | tr -d ' ') files"
  if [[ "${GO}" != "--go" ]]; then echo "dry run only; pass --go to copy"; rm -f "${list}"; exit 0; fi
  [[ -w "${STORE}" ]] || { echo "${STORE} is not writable"; exit 1; }
  mkdir -p "${remote}"
  (cd "${dir}" && hash_list < "${list}" > "${man}")
  # -rt (no -a): SMB shares keep no Unix owner/permissions. --partial resumes. Never --delete.
  rsync -rt --partial --progress --files-from="${list}" "${dir}/" "${remote}/"
  cp "${dir}/${man}" "${remote}/${man}"
  rm -f "${list}"
  echo "copied. now run: STORE='${STORE}' bash scripts/sync_store.sh verify ${KIND}"
elif [[ "${CMD}" == verify ]]; then
  [[ -f "${remote}/${man}" ]] || { echo "no manifest at ${remote}/${man}"; exit 1; }
  (cd "${remote}" && shasum -a 256 -c "${man}" --quiet) && echo "VERIFIED: every file on the store matches its manifest"
elif [[ "${CMD}" == pull ]]; then
  [[ -f "${remote}/${man}" ]] || { echo "no manifest at ${remote}/${man}"; exit 1; }
  echo "store : ${remote}"; echo "local : ${dir}"
  if [[ "${GO}" != "--go" ]]; then echo "dry run only; pass --go to copy"; exit 0; fi
  mkdir -p "${dir}"
  rsync -rt --partial --progress --exclude "${man}" "${remote}/" "${dir}/"
  (cd "${dir}" && shasum -a 256 -c "${remote}/${man}" --quiet) && echo "VERIFIED local copy"
else  # prune-plan: local files whose hash equals the store manifest. Prints only.
  [[ -f "${remote}/${man}" ]] || { echo "no manifest at ${remote}/${man}: nothing is verified yet"; exit 1; }
  (cd "${remote}" && shasum -a 256 -c "${man}" --quiet) || { echo "store copy does not verify; no plan"; exit 1; }
  echo "# local files that exist on the store with the same SHA-256 (proposal only; nothing deleted)"
  mine="$(mktemp)"; theirs="$(mktemp)"
  (cd "${dir}" && file_list "${KIND}" | hash_list) | sort > "${mine}"
  sort "${remote}/${man}" > "${theirs}"
  comm -12 "${mine}" "${theirs}" | cut -c67-
  rm -f "${mine}" "${theirs}"
fi
