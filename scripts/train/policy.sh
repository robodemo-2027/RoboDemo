#!/usr/bin/env bash
set -euo pipefail
model="${1:?Specify full50, c15, c30, c45, or c15-wo}"
shift
case "$model" in
  full50|c15|c30|c45|c15-wo) ;;
  *) printf 'Unknown model: %s\n' "$model" >&2; exit 2 ;;
esac
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
nodes="${NNODES:-1}"
ranks="${NPROC_PER_NODE:-1}"
if [[ "$nodes" == 1 ]]; then
  topology=(--standalone --nnodes=1 --nproc_per_node="$ranks")
else
  : "${MASTER_ADDR:?Set the rank-zero address for multi-node training}"
  : "${NODE_RANK:?Set this node rank}"
  topology=(--nnodes="$nodes" --nproc_per_node="$ranks" --node_rank="$NODE_RANK"
            --master_addr="$MASTER_ADDR" --master_port="${MASTER_PORT:-29501}")
fi
exec torchrun "${topology[@]}" "$root/training/train_policy.py" --model "$model" "$@"
