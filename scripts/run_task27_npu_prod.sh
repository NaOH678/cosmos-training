#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/outputs/sim_task27_wam_npu_8card_30k_opt_20261202}"
export JOB_NAME="${JOB_NAME:-sim_task27_wam_npu_8card_30k_opt}"

# Standard Task 27 30k training recipe (same as config/train.env)
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
export GRAD_ACCUM_ITER="${GRAD_ACCUM_ITER:-1}"
export MAX_ITER="${MAX_ITER:-30000}"
export SAVE_ITER="${SAVE_ITER:-5000}"
export CYCLE_LENGTH="${CYCLE_LENGTH:-40000}"
export TRAIN_SEED="${TRAIN_SEED:-42}"
export RUN_VALIDATION="${RUN_VALIDATION:-true}"
export VALIDATION_ITER="${VALIDATION_ITER:-2000}"
export BASELINE_MONITOR="${BASELINE_MONITOR:-1}"
export BENCH_WARMUP_STEPS="${BENCH_WARMUP_STEPS:-50}"
export ALLOW_RESUME="${ALLOW_RESUME:-0}"
export TRAIN_WORKERS="${TRAIN_WORKERS:-4}"
export LOGGING_ITER="${LOGGING_ITER:-50}"

# Verified 8x910B production optimizations (ab19-sac-up8: 3.75-3.84 s/step, retries=0, 0s compile)
export TASK_QUEUE_ENABLE=2
export COMBINED_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export COSMOS_NPU_FA_TND=1
export COSMOS_NPU_SYNC_CACHE=1
export COSMOS_NPU_RS_PREMUL=1
export COSMOS_LITEGEN_OPTIM_FOREACH=1
export COSMOS_NPU_RMSNORM="${COSMOS_NPU_RMSNORM:-0}"
export COSMOS_NPU_ROTARY=1
export COSMOS_NPU_FAST_TIMESTEP=1
export COSMOS_NPU_SKIP_NAN_INTERVAL=100
export COSMOS_NPU_SEGMENTS_LAZY=1
export COSMOS_ALLOW_NPU_COMPILE=1
export COSMOS_NPU_COMPILE_WHOLE_BLOCK=0
export COSMOS_NPU_PACKED_CUSTOM_OP=0
export COSMOS_NPU_DISABLE_ATTN_DYNAMO=0
export COSMOS_NPU_NATIVE_GQA=1
export COSMOS_NPU_TRITON_SCATTER=1
export COSMOS_NPU_COMPILED_FUSIONS=0
export COSMOS_NPU_NORM_ROPE=1
export COSMOS_NPU_TRITON_ADD_RMSNORM=1
export COSMOS_NPU_TRITON_RMSNORM=1
export COSMOS_NPU_AC_SAVE_UP_LAYERS=8
export COSMOS_NPU_RESIDUAL_RMSNORM=0
export COSMOS_NPU_PACK_TILED=0
export COSMOS_NPU_CPU_PIN=0
export COSMOS_NPU_JITTER_DIAG=0
export COSMOS_EXTRA_PYTHONPATH=/mnt/triton-ascend-pkgs

export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29644}
export WORLD_SIZE=${WORLD_SIZE:-1}
export RANK=${RANK:-0}
unset BATCH_SIZE NNODES NODE_RANK

exec bash scripts/submit_sensecore.sh --     'model.config.activation_checkpointing.save_ops_regex=["_flash_attn.*forward","npu_fusion_attention"]'     model.config.compile.enabled=True     trainer.logging_iter=50     trainer.callbacks.manual_gc.every_n=10     trainer.callbacks.mfu.every_n=100     trainer.callbacks.ofu.every_n=100     trainer.callbacks.sequence_packing_padding.every_n=100     dataloader_train.dataloader.prefetch_factor=4     trainer.profiling.enable_profiling=False
