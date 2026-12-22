#!/usr/bin/env bash
# Copy the data bundle to the mounted RDS project. Does nothing unless --go is given.
# Check first that the other upload has finished and that there is enough free space.
set -euo pipefail
SRC="${SRC:-$(cd "$(dirname "$0")/../.." && pwd)/MoE_DDI_RDS_bundle}"
DEST_ROOT="${DEST_ROOT:?set DEST_ROOT to the research-data project folder (the MoE_DDI_data folder is created inside it)}"
DEST="${DEST_ROOT}/MoE_DDI_data"
echo "source     : ${SRC} ($(du -sh "${SRC}" | cut -f1))"
echo "destination: ${DEST}"
df -h "${DEST_ROOT}" | tail -1
if [[ "${1:-}" != "--go" ]]; then echo "dry run only; pass --go to copy"; exit 0; fi
[[ -w "${DEST_ROOT}" ]] || { echo "${DEST_ROOT} is not writable"; exit 1; }
mkdir -p "${DEST}"
# -rt (no -a): SMB shares do not keep Unix owner/permissions. --partial resumes interrupted files.
rsync -rtv --partial --progress --exclude '.DS_Store' "${SRC}/" "${DEST}/"
echo "copied. verify with: (cd '${DEST}' && shasum -a 256 -c SHA256SUMS.txt)"
