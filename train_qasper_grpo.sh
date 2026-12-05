#!/usr/bin/env bash
set -euo pipefail

mode="${1:-}"
case "$mode" in
    sparse) shaping=false ;;
    shaped) shaping=true ;;
    *) echo "Usage: bash train_qasper_grpo.sh {sparse|shaped} [Hydra overrides...]" >&2; exit 2 ;;
esac
shift

cd "$(dirname "${BASH_SOURCE[0]}")"
data_dir="${QASPER_DATA_DIR:-data/qasper}"
val_split="${QASPER_VAL_SPLIT:-dev}"
for path in "$data_dir/train.parquet" "$data_dir/$val_split.parquet"; do
    if [[ ! -f "$path" ]]; then
        echo "Missing $path. Run python scripts/data_process/qasper.py first." >&2
        exit 1
    fi
done

# Select all three shaping switches explicitly for a matched ablation.
unset SEARCH_R1_SHAPED
export WAND_PROJECT="${WAND_PROJECT:-TrajSES-PaperEvidence}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qasper-grpo-$mode}"

bash train_grpo.sh \
    "data.train_files=$data_dir/train.parquet" \
    "data.val_files=$data_dir/$val_split.parquet" \
    data.train_batch_size=64 \
    data.val_batch_size=64 \
    data.val_drop_last=false \
    data.max_obs_length=1024 \
    data.max_prompt_length=6144 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size=32 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=64 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=64 \
    trainer.logger='[console]' \
    trainer.total_epochs=3 \
    trainer.total_training_steps=null \
    trainer.test_freq=10 \
    trainer.save_freq=20 \
    trainer.answer_check_method=f1 \
    "trainer.ses_shaping=$shaping" \
    "trainer.information_gain=$shaping" \
    "trainer.redundancy_penalty=$shaping" \
    "retriever.url=${QASPER_RETRIEVER_URL:-http://127.0.0.1:8000/retrieve}" \
    "$@"
