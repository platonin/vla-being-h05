#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
# Do not force expandable_segments: some managed CUDA runtimes do not support it.
# A user-provided PYTORCH_CUDA_ALLOC_CONF is still inherited unchanged.

PRETRAIN_MODEL="${PRETRAIN_MODEL:-/path/to/InternVL3_5-2B}"
EXPERT_MODEL="${EXPERT_MODEL:-/path/to/Qwen3-0.6B}"
RESUME_PATH="${RESUME_PATH:-/path/to/Being-H05-2B}"
DATASET_CONFIG_FILE="${DATASET_CONFIG_FILE:-configs/posttrain/franka/franka_example.yaml}"

NUM_GPUS="${NUM_GPUS:-2}"
MASTER_PORT="${MASTER_PORT:-29527}"
MAX_STEPS="${MAX_STEPS:-2000}"
SAVE_STEPS="${SAVE_STEPS:-250}"
SAVE_STEPS_START="${SAVE_STEPS_START:-0}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
NUM_WORKERS="${NUM_WORKERS:-2}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
ACTION_CHUNK_LENGTH="${ACTION_CHUNK_LENGTH:-16}"
FRAME_STEP_SIZE_OVERRIDE="${FRAME_STEP_SIZE_OVERRIDE:-}"
ACTION_STEP_SIZE="${ACTION_STEP_SIZE:-1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs/tensorboard}"
RUN_NAME="${RUN_NAME:-}"
SAVE_LAST="${SAVE_LAST:-True}"
VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.1}"
VALIDATION_SEED="${VALIDATION_SEED:-42}"
VALIDATION_INTERVAL="${VALIDATION_INTERVAL:-250}"
VALIDATION_BATCHES="${VALIDATION_BATCHES:-20}"
VALIDATION_AT_START="${VALIDATION_AT_START:-True}"
SAVE_BEST_VALIDATION="${SAVE_BEST_VALIDATION:-True}"
EXTRA_TRAIN_ARGS=()
SAMPLING_ARGS=()

usage() {
  cat <<'EOF'
Usage: bash train_franka_beingh.sh [options] [-- extra train.py args]

  --gpus N                 Number of GPUs (default: 2)
  --steps N                Number of optimizer steps (default: 2000)
  --lr LR                  Learning rate (default: 2e-5)
  --save-steps N           Checkpoint interval (default: 250)
  --save-start N           Start periodic saving after this step
  --save-last BOOL         Save the final checkpoint: True/False
  --validation-fraction F  Held-out episode fraction; 0 disables validation (default: 0.1)
  --validation-seed N      Deterministic episode split seed (default: 42)
  --validation-interval N  Validate every N optimizer steps (default: 250)
  --validation-batches N   Packed validation batches per GPU (default: 20)
  --validation-at-start B  Evaluate the pretrained baseline: True/False
  --save-best-validation B Save each newly best offline checkpoint: True/False
  --disable-validation     Train on all episodes without an offline validation split
  --workers N              DataLoader workers (default: 2)
  --prefetch-factor N      Prefetched batches per worker (default: 2)
  --action-chunk-length N  Predicted action horizon (default: 16)
  --temporal-stride N      Use every Nth anchor and future action target
  --frame-step-size N      Use every Nth frame as a sample anchor only
  --action-step-size N     Frame interval between action targets (default: 1)
  --dataset-config PATH    Franka dataset YAML
  --pretrain-model PATH    InternVL3.5 checkpoint
  --expert-model PATH      Qwen3 expert checkpoint
  --resume-from PATH       Being-H0.5 checkpoint
  --run-name NAME          Output directory name
  --output-root PATH       Output root
  --log-dir PATH           TensorBoard log root
  --master-port PORT       torchrun rendezvous port
EOF
}

need_value() {
  if [[ $# -lt 2 || "$2" == --* ]]; then
    echo "Missing value for $1" >&2
    exit 2
  fi
}

require_existing_path() {
  local name="$1"
  local path="$2"
  if [[ "${path}" == /path/to/* || ! -e "${path}" ]]; then
    echo "${name} is not set to an existing path: ${path}" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --gpus) need_value "$@"; NUM_GPUS="$2"; shift 2 ;;
    --steps|--max-steps) need_value "$@"; MAX_STEPS="$2"; shift 2 ;;
    --lr|--learning-rate) need_value "$@"; LEARNING_RATE="$2"; shift 2 ;;
    --save-steps) need_value "$@"; SAVE_STEPS="$2"; shift 2 ;;
    --save-start|--save-steps-start) need_value "$@"; SAVE_STEPS_START="$2"; shift 2 ;;
    --save-last) need_value "$@"; SAVE_LAST="$2"; shift 2 ;;
    --validation-fraction) need_value "$@"; VALIDATION_FRACTION="$2"; shift 2 ;;
    --validation-seed) need_value "$@"; VALIDATION_SEED="$2"; shift 2 ;;
    --validation-interval) need_value "$@"; VALIDATION_INTERVAL="$2"; shift 2 ;;
    --validation-batches) need_value "$@"; VALIDATION_BATCHES="$2"; shift 2 ;;
    --validation-at-start) need_value "$@"; VALIDATION_AT_START="$2"; shift 2 ;;
    --save-best-validation) need_value "$@"; SAVE_BEST_VALIDATION="$2"; shift 2 ;;
    --disable-validation) VALIDATION_FRACTION="0"; shift ;;
    --weight-decay) need_value "$@"; WEIGHT_DECAY="$2"; shift 2 ;;
    --warmup-ratio) need_value "$@"; WARMUP_RATIO="$2"; shift 2 ;;
    --workers|--num-workers) need_value "$@"; NUM_WORKERS="$2"; shift 2 ;;
    --prefetch-factor) need_value "$@"; PREFETCH_FACTOR="$2"; shift 2 ;;
    --action-chunk-length) need_value "$@"; ACTION_CHUNK_LENGTH="$2"; shift 2 ;;
    --temporal-stride)
      need_value "$@"
      FRAME_STEP_SIZE_OVERRIDE="$2"
      ACTION_STEP_SIZE="$2"
      shift 2
      ;;
    --frame-step-size) need_value "$@"; FRAME_STEP_SIZE_OVERRIDE="$2"; shift 2 ;;
    --action-step-size) need_value "$@"; ACTION_STEP_SIZE="$2"; shift 2 ;;
    --dataset-config|--dataset-config-file) need_value "$@"; DATASET_CONFIG_FILE="$2"; shift 2 ;;
    --pretrain-model) need_value "$@"; PRETRAIN_MODEL="$2"; shift 2 ;;
    --expert-model) need_value "$@"; EXPERT_MODEL="$2"; shift 2 ;;
    --resume-from) need_value "$@"; RESUME_PATH="$2"; shift 2 ;;
    --run-name) need_value "$@"; RUN_NAME="$2"; shift 2 ;;
    --output-root) need_value "$@"; OUTPUT_ROOT="$2"; shift 2 ;;
    --log-dir) need_value "$@"; LOG_DIR="$2"; shift 2 ;;
    --master-port) need_value "$@"; MASTER_PORT="$2"; shift 2 ;;
    --) shift; EXTRA_TRAIN_ARGS+=("$@"); break ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! [[ "${ACTION_STEP_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "--action-step-size must be a positive integer: ${ACTION_STEP_SIZE}" >&2
  exit 2
fi
if [[ -n "${FRAME_STEP_SIZE_OVERRIDE}" ]]; then
  if ! [[ "${FRAME_STEP_SIZE_OVERRIDE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "--frame-step-size must be a positive integer: ${FRAME_STEP_SIZE_OVERRIDE}" >&2
    exit 2
  fi
  SAMPLING_ARGS+=(--frame_step_size_override "${FRAME_STEP_SIZE_OVERRIDE}")
fi
SAMPLING_ARGS+=(--action_step_size "${ACTION_STEP_SIZE}")

MODEL_NAME="${RUN_NAME:-franka_beingh_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_ROOT}/${MODEL_NAME}"

cd "${PROJECT_ROOT}"
require_existing_path "PRETRAIN_MODEL" "${PRETRAIN_MODEL}"
require_existing_path "EXPERT_MODEL" "${EXPERT_MODEL}"
require_existing_path "RESUME_PATH" "${RESUME_PATH}"
require_existing_path "DATASET_CONFIG_FILE" "${DATASET_CONFIG_FILE}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

echo "================================================================"
echo "Starting Being-H0.5 Franka training"
echo "Output: ${OUTPUT_DIR}"
echo "GPUs: ${NUM_GPUS} | steps: ${MAX_STEPS} | lr: ${LEARNING_RATE}"
echo "Dataset config: ${DATASET_CONFIG_FILE}"
echo "Temporal sampling: anchor step=${FRAME_STEP_SIZE_OVERRIDE:-from YAML} | action step=${ACTION_STEP_SIZE} | chunk=${ACTION_CHUNK_LENGTH}"
echo "Validation: fraction=${VALIDATION_FRACTION} | seed=${VALIDATION_SEED} | every=${VALIDATION_INTERVAL} steps | batches/GPU=${VALIDATION_BATCHES}"
echo "Cartesian action conversion: absolute dataset targets -> relative chunks"
echo "================================================================"

python -m torch.distributed.run \
  --nnodes=1 --node_rank=0 \
  --nproc_per_node="${NUM_GPUS}" \
  --master_port="${MASTER_PORT}" \
  BeingH/train/train.py \
  --mllm_path "${PRETRAIN_MODEL}" \
  --expert_path "${EXPERT_MODEL}" \
  --resume_from "${RESUME_PATH}" \
  --resume_model_only True \
  --layer_module Qwen3MoTDecoderLayer \
  --use_expert True \
  --use_flow_matching True \
  --llm_qk_norm True \
  --freeze_mllm False \
  --freeze_vit_mlp False \
  --action_chunk_length "${ACTION_CHUNK_LENGTH}" \
  "${SAMPLING_ARGS[@]}" \
  --is_relative True \
  --max_num_tokens 8704 \
  --max_num_tokens_per_sample 8704 \
  --expected_num_tokens 8192 \
  --prefer_buffer_before 4096 \
  --max_buffer_size 4 \
  --attn_mode causal \
  --max_view_num -1 \
  --use_fixed_view False \
  --force_image_size 224 \
  --down_sample_ratio 0.5 \
  --dataset_config_file "${DATASET_CONFIG_FILE}" \
  --validation_fraction "${VALIDATION_FRACTION}" \
  --validation_seed "${VALIDATION_SEED}" \
  --validation_interval "${VALIDATION_INTERVAL}" \
  --validation_batches "${VALIDATION_BATCHES}" \
  --validation_at_start "${VALIDATION_AT_START}" \
  --save_best_validation "${SAVE_BEST_VALIDATION}" \
  --save_merged_metadata True \
  --conv_style being_h0 \
  --vision_select_layer -1 \
  --prompt_template long \
  --output_dir "${OUTPUT_DIR}" \
  --logging_dir "${LOG_DIR}" \
  --num_workers "${NUM_WORKERS}" \
  --prefetch_factor "${PREFETCH_FACTOR}" \
  --max_steps "${MAX_STEPS}" \
  --save_model_only False \
  --save_last "${SAVE_LAST}" \
  --save_steps "${SAVE_STEPS}" \
  --save_steps_start "${SAVE_STEPS_START}" \
  --logging_steps 10 \
  --learning_rate "${LEARNING_RATE}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --warmup_ratio "${WARMUP_RATIO}" \
  --lr_scheduler cosine \
  --grad_checkpoint False \
  --gradient_accumulation_steps 2 \
  --use_mpg True \
  --mpg_lambda 0.1 \
  --mpg_num_projections 32 \
  --mpg_refinement_iters 1 \
  --mpg_gate_temperature 1.0 \
  --mpg_use_stop_gradient True \
  --use_training_time_rtc False \
  --simulated_delay 0 \
  --rtc_delay_exp_weight True \
  --use_inference_prefix_overwrite True \
  "${EXTRA_TRAIN_ARGS[@]}" \
  2>&1 | tee "${OUTPUT_DIR}/training.log"
