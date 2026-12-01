#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OUTPUT_ROOT=/mnt/outputs/prof_t27_npu_ab16_fg_nr
export JOB_NAME=prof_t27_npu_ab16_fg_nr
export MAX_ITER=28
export SAVE_ITER=999999
export COSMOS_DIAG_SKIP_FINAL_CHECKPOINT=1
export RUN_VALIDATION=false
export BENCH_WARMUP_STEPS=10
export TRAIN_WORKERS=8
export TASK_QUEUE_ENABLE=2
export COMBINED_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export COSMOS_NPU_FAST_TIMESTEP=1
export COSMOS_NPU_SKIP_NAN_INTERVAL=100
export COSMOS_ALLOW_NPU_COMPILE=1
export COSMOS_NPU_COMPILE_WHOLE_BLOCK=1
export COSMOS_NPU_COMPILE_DYNAMIC=auto
export COSMOS_NPU_PACKED_CUSTOM_OP=1
export COSMOS_NPU_DISABLE_ATTN_DYNAMO=0
export COSMOS_NPU_NATIVE_GQA=1
export COSMOS_NPU_TRITON_SCATTER=1
export COSMOS_NPU_COMPILED_FUSIONS=1
export COSMOS_NPU_USE_COMPILED_RELU2=0
export COSMOS_NPU_NORM_ROPE=1
export COSMOS_NPU_RESIDUAL_RMSNORM=0
export COSMOS_NPU_PACK_TILED=0
export TORCH_LOGS=recompiles,graph_breaks
export COSMOS_NPU_SEGMENTS_LAZY=1
export COSMOS_NPU_JITTER_DIAG=1
export COSMOS_EXTRA_PYTHONPATH=/mnt/cosmos-compile-20261201/dependencies/npu_post7:/mnt/triton-ascend-pkgs
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29661}
export WORLD_SIZE=${WORLD_SIZE:-1}
export RANK=${RANK:-0}
unset BATCH_SIZE NNODES NODE_RANK
exec bash scripts/submit_sensecore.sh --     "model.config.activation_checkpointing.save_ops_regex=[\"_flash_attn.*forward\",\"npu_fusion_attention\",\"^packed_attention.default$\"]"     model.config.compile.enabled=True     trainer.logging_iter=50     trainer.callbacks.iter_speed.hit_thres=29     trainer.callbacks.manual_gc.every_n=10     trainer.callbacks.mfu.every_n=100     trainer.callbacks.ofu.every_n=100     trainer.callbacks.sequence_packing_padding.every_n=100     dataloader_train.dataloader.prefetch_factor=4     trainer.profiling.enable_profiling=True     trainer.profiling.profile_freq=23     trainer.profiling.profile_warmup=2     trainer.profiling.profile_active=1     'trainer.profiling.target_ranks=[0]'     trainer.profiling.record_shape=True     trainer.profiling.with_stack=False
