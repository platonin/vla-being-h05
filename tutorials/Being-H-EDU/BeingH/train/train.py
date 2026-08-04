# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates.
# Copyright (c) 2026 BeingBeyond Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by BeindBeyond Ltd. and/or its affiliates. on 2026-01-10.

import functools
import gc
import json
import logging
import os
import random
import warnings
from copy import deepcopy
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from time import time
from typing import Optional
 
import numpy as np
import pytz
import torch
import torch.distributed as dist
import yaml
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    StateDictType,
    FullStateDictConfig,
)
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import HfArgumentParser, TrainingArguments, set_seed
from transformers.optimization import (
    get_cosine_with_min_lr_schedule_with_warmup,
    get_constant_schedule_with_warmup,
)
 
from BeingH.dataset.base_dataset import PackedDataset, collate_wrapper, RobotDatasetConfig
from BeingH.model.beingvla import BeingH, BeingHConfig
from BeingH.train.train_utils import (
    create_logger,
    loading_ckpt_from_pretrained,
    add_special_tokens,
    get_latest_ckpt,
    #save_dataset_metadata
)
from BeingH.train.fsdp_utils import (
    FSDPCheckpoint,
    FSDPConfig,
    grad_checkpoint_check_fn,
    fsdp_wrapper,
)

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

os.environ['TOKENIZERS_PARALLELISM'] = 'true'

# ==============================================================================
# Argument Definitions
# ==============================================================================

@dataclass
class ModelArguments:
    """Model architecture and configuration arguments."""

    # Model paths
    mllm_path: str = field(
        default="",
        metadata={"help": "Path of the pretrained MLLM model."}
    )
    vit_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to a pretrained model (local or from huggingface.co/models).'}
    )
    llm_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to a pretrained model (local or from huggingface.co/models).'}
    )
    expert_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to a pretrained model (local or from huggingface.co/models).'}
    )

    # Architecture
    connector_arch: Optional[str] = field(
        default="internvl_connector",
        metadata={'help': 'connector name for MLLM.'}
    )
    layer_module: str = field(
        default="Qwen2MoTDecoderLayer",
        metadata={"help": "Python class name of the decoder layer to instantiate."}
    )
    llm_qk_norm: bool = field(
        default=True,
        metadata={"help": "Enable QK LayerNorm (qk_norm) inside the attention blocks."}
    )
    tie_word_embeddings: bool = field(
        default=False,
        metadata={"help": "Share input and output word embeddings (tied embeddings)."}
    )
    vision_select_layer: int = field(
        default=-1,
        metadata={'help': 'Specify the layer of ViT feature map to use. Default is -1 for the last layer.'},
    )
    grad_checkpoint: bool = field(
        default=False,
        metadata={'help': 'Set to True to use gradient checkpointing. Default is True.'},
    )
    attn_mode: str = field(
        default="causal",
        metadata={'help': 'Set the attention mode (causal/full/noise).'}
    )

    # Action generation
    gen_action_type: str = field(
        default="prop_hidden", metadata={'help': 'Set generation action hidden state'}
    )
    layer_select_for_action: int = field(
        default=-1, metadata={'help': 'layer_select_for_action'}
    )
    action_token_num: int = field(
        default=16, metadata={'help': 'action_token_num'}
    )
    action_chunk_length: int = field(
        default=16, metadata={'help': 'action chunk.'}
    )
    num_inference_timesteps: int = field(
        default=4, metadata={'help': 'num_inference_timesteps'}
    )
    use_flow_matching: bool = field(
        default=False, metadata={'help': 'Use Flow Matching'}
    )

    # Action expert (MoT)
    use_expert: bool = field(
        default=True, metadata={'help': 'Use Expert'}
    )

    # Multi-view configuration
    max_view_num: int = field(
        default=-1,
        metadata={"help": "max image view we use for robot control episodes"}
    )
    use_fixed_view: bool = field(
        default=False,
        metadata={"help": "whether to use ego view only"}
    )
    
    # MPG enhancement
    use_mpg: bool = field(
        default=False,
        metadata={"help": "Enable MPG for action refinement"}
    )
    mpg_num_projections: int = field(
        default=32,
        metadata={"help": "Sliced Wasserstein projections for MPG"}
    )
    mpg_lambda: float = field(
        default=0.0,
        metadata={"help": "MPG residual strength (e.g., 0.1)"}
    )
    mpg_use_stop_gradient: bool = field(
        default=True,
        metadata={"help": "Stop gradient on MPG gate"}
    )
    mpg_refinement_iters: int = field(
        default=1,
        metadata={"help": "MPG refinement iterations at inference"}
    )
    mpg_gate_temperature: float = field(
        default=2.0,
        metadata={"help": "MPG gate temperature (higher = softer gating)"}
    )

    # Training-time RTC (Real-Time Control)
    use_training_time_rtc: bool = field(
        default=False,
        metadata={"help": "Enable training-time RTC for temporal continuity"}
    )
    simulated_delay: Optional[int] = field(
        default=None,
        metadata={"help": "Max simulated delay for RTC (e.g., 10 for ~200ms latency)"}
    )
    rtc_delay_exp_weight: bool = field(
        default=True,
        metadata={"help": "Use exponential weighting for RTC delay sampling"}
    )
    use_inference_prefix_overwrite: bool = field(
        default=False,
        metadata={"help": "Enable prefix overwriting at inference"}
    )


@dataclass
class DataTrainingArguments:
    """Data loading and preprocessing arguments."""

    # Dataset configuration
    dataset_config_file: str = field(
        default="data/configs/example.yaml",
        metadata={"help": "YAML file specifying dataset groups, weights, and preprocessing rules."}
    )
    prompt_template: str = field(
        default="long", metadata={'help': 'prompt_template'}
    )
    conv_style: str = field(
        default='internlm2-chat', metadata={'help': 'Prompt style for a conversation.'}
    )

    # Image preprocessing
    force_image_size: int = field(
        default=448,
        metadata={'help': 'Set the desired size for the image. Default is 448.'},
    )
    down_sample_ratio: float = field(
        default=0.5,
        metadata={'help': 'Set the desired down-sampling ratio for the image. Default is 0.5.'},
    )

    # Data loading
    prefetch_factor: int = field(
        default=2,
        metadata={"help": "How many batches each DataLoader worker pre-loads in advance."}
    )
    use_data_resampling: bool = field(
        default=False,
        metadata={'help': 'Set to True to use data resampling. Default is False.'},
    )
    
    # Augmentation
    vit_dropout_prob: float = field(
        default=0.,
        metadata={"help": "Probability of dropping ViT visual features during training for robotic tasks."}
    )
    state_dropout_prob: float = field(
        default=0.,
        metadata={"help": "Probability of dropping state features during training for robotic tasks."}
    )

    # Action space
    is_relative: bool = field(
        default=False,
        metadata={'help': 'Use relative action or not'},
    )
    is_abstract_action: bool = field(
        default=False,
        metadata={'help': 'Use abstract action or not'},
    )
    action_step_size: int = field(
        default=1,
        metadata={
            "help": "Frame interval between consecutive action targets. "
            "For example, 2 samples targets at +2, +4, ..., frames."
        },
    )
    frame_step_size_override: Optional[int] = field(
        default=None,
        metadata={
            "help": "Override frame_step_size for every dataset in the YAML. "
            "This controls which frames may serve as sample anchors."
        },
    )
    override_stats_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a pre-computed, structured statistics JSON file to override automatic calculation."}
    )

    # Episode-level validation
    validation_fraction: float = field(
        default=0.0,
        metadata={
            "help": "Fraction of whole episodes reserved for validation. Zero disables validation."
        },
    )
    validation_seed: int = field(
        default=42,
        metadata={"help": "Seed for the deterministic episode-level train/validation split."},
    )
    

@dataclass
class TrainingArguments(TrainingArguments):
    """Extended training arguments for FSDP and custom features."""

    # Data packing
    num_workers: int = field(
        default=4,
        metadata={"help": "Number of background workers for the PyTorch DataLoader."}
    )
    expected_num_tokens: int = field(
        default=32768,
        metadata={"help": "Soft target token count; yield the batch once it reaches or exceeds this size."}
    )
    max_num_tokens_per_sample: int = field(
        default=8192,
        metadata={"help": "Maximum tokens allowed in one raw sample; longer samples are skipped."}
    )
    max_num_tokens: int = field(
        default=32768,
        metadata={"help": "Hard limit on tokens in a packed batch; flush if adding a sample would exceed it."}
    )
    prefer_buffer_before: int = field(
        default=16384,
        metadata={"help": "While batch length is below this, pop from the overflow buffer before new sampling."}
    )
    max_buffer_size: int = field(
        default=50,
        metadata={"help": "Maximum number of oversized samples kept in the overflow buffer."}
    )

    # Optimization
    gradient_accumulation_steps: int = field(
        default=1,
        metadata={"help": "Number of updates steps to accumulate before performing a backward/update pass."}
    )
    beta1: float = field(default=0.9, metadata={"help": "AdamW β₁"})
    beta2: float = field(default=0.999, metadata={"help": "AdamW β₂"})
    eps: float = field(default=1e-8, metadata={"help": "AdamW ε"})
    max_grad_norm: float = field(
        default=1.0,
        metadata={"help": "Gradient clipping threshold (L2 norm)."}
    )

    # Learning rate schedule
    warmup_steps: int = field(
        default=2000,
        metadata={"help": "Linear warm-up steps before applying the main LR schedule."}
    )
    lr_scheduler: str = field(
        default="cosine",
        metadata={"help": "Type of LR schedule: 'constant' or 'cosine'."}
    )
    min_lr: float = field(
        default=1e-7,
        metadata={"help": "Minimum learning rate for cosine schedule (ignored for constant)."}
    )
    
    # FSDP configuration
    use_gradient_checkpoint: bool = field(
        default=False,
        metadata={"help": "Enable gradient checkpointing, will slow down training speed."}
    )
    sharding_strategy: str = field(
        default="SHARD_GRAD_OP",
        metadata={"help": "FSDP sharding strategy: FULL_SHARD, SHARD_GRAD_OP, HYBRID_SHARD, etc."}
    )
    backward_prefetch: str = field(
        default="BACKWARD_PRE",
        metadata={"help": "FSDP backward prefetch strategy (BACKWARD_PRE or NO_PREFETCH)."}
    )
    cpu_offload: bool = field(
        default=False,
        metadata={"help": "Enable FSDP parameter offload to CPU."}
    )
    num_replicate: int = field(
        default=1,
        metadata={"help": "Number of model replicas per GPU rank for tensor parallelism."}
    )
    num_shard: int = field(
        default=8,
        metadata={"help": "Number of parameter shards when using FSDP HYBRID_SHARD."}
    )
    
    # Module freezing
    freeze_mllm: bool = field(
        default=False,
        metadata={"help": "Keep the entire vlm model weights fixed (no gradient updates)."}
    )
    freeze_llm: bool = field(
        default=False,
        metadata={"help": "Keep language-model weights fixed (no gradient updates)."}
    )
    freeze_vit: bool = field(
        default=False,
        metadata={"help": "Keep ViT weights fixed during training."}
    )
    freeze_vit_mlp: bool = field(
        default=True,
        metadata={"help": "Keep ViT MLP weights fixed during training."
                  "It will be used only when freeze_mllm or freeze_vit is True"
                  "so default it is True (allow mllm or vit to be entirely frozen by default)"}
    )

    # Checkpoint management
    auto_resume: bool = field(
        default=False,
        metadata={"help": "Automatically pick up the latest checkpoint found in checkpoint_dir."}
    )
    resume_from: str = field(
        default=None,
        metadata={"help": "Explicit checkpoint path to resume from (overrides auto_resume)." }
    )
    resume_model_only: bool = field(
        default=False,
        metadata={"help": "Load only model weights, ignoring optimizer/scheduler states."}
    )
    save_model_only: bool = field(
        default=False,
        metadata={"help": "Save only model weights, ignoring optimizer/scheduler states."}
    )
    save_last: bool = field(
        default=False,
        metadata={"help": "whether to save checkpoint for the last step."}
    )
    save_steps_start: int = field(
        default=25000,
        metadata={"help": "Start saving checkpoints only after this step (exclusive)."}
    )

    validation_interval: int = field(
        default=250,
        metadata={"help": "Run offline validation every N optimizer steps."},
    )
    validation_batches: int = field(
        default=20,
        metadata={"help": "Number of packed validation batches evaluated per rank."},
    )
    validation_at_start: bool = field(
        default=True,
        metadata={"help": "Measure a reproducible validation baseline before optimization."},
    )
    save_best_validation: bool = field(
        default=True,
        metadata={
            "help": "Save a checkpoint whenever the lowest offline validation loss improves."
        },
    )

    logging_dir: str = field(
        default="results/tensorboard",
        metadata={"help": "tensorboard project dir" }
    )

    # --- dataset metadata ---
    save_merged_metadata: bool = field(
        default=False,
        metadata={"help": "Save merged statistics across all dataset variants (default: nested format for backward compatibility)."}
    )

# ==============================================================================
# Helper Functions
# ==============================================================================

def setup_distributed():
    """Initialize distributed training environment."""
    dist.init_process_group("nccl")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    return dist.get_rank() % torch.cuda.device_count()


def setup_logging(output_dir: str, rank: int) -> logging.Logger:
    """Create logger for current process."""
    return create_logger(output_dir, rank) if rank == 0 else create_logger(None, rank)


def setup_tensorboard(logging_dir: str, checkpoint_name: str, rank: int) -> Optional[SummaryWriter]:
    """Initialize TensorBoard writer for rank 0."""
    if rank != 0:
        return None
    
    tz = pytz.timezone('Asia/Shanghai')
    timestamp = datetime.now(tz).strftime(f"%Y-%m-%d-%H_{checkpoint_name}")
    return SummaryWriter(log_dir=f'{logging_dir}/{timestamp}')


def resolve_checkpoint_path(training_args: TrainingArguments, logger: logging.Logger):
    """Determine checkpoint path and mode based on arguments."""
    if training_args.auto_resume:
        resume_from = get_latest_ckpt(training_args.output_dir)
        if resume_from is None:
            resume_from = training_args.resume_from
            resume_model_only = training_args.resume_model_only
        else:
            logger.info(f"Auto-resuming from: {resume_from}")
            resume_model_only = False
    else:
        resume_from = training_args.resume_from
        resume_model_only = training_args.resume_model_only
    
    return resume_from, resume_model_only


def apply_model_freezing(
    model: BeingH,
    training_args: TrainingArguments,
    mllm_layer_names: list,
    num_old_tokens: int,
    logger: logging.Logger
):
    """Apply module freezing based on training arguments."""

    # Freeze multimodal LLM (keep only expert/action parameters active)
    if training_args.freeze_mllm:
        for name, param in model.named_parameters():
            if name in mllm_layer_names:
                param.requires_grad = False
            if "connector" in name and training_args.freeze_vit_mlp:
                param.requires_grad = False

        model.vit_model.eval()
        logger.info("Froze multimodal LLM (except action expert)")
    
    # Freeze language model (optionally unfreeze new token embeddings)
    if training_args.freeze_llm:
        model.language_model.eval()
        for param in model.language_model.parameters():
            param.requires_grad = False
        
        # Selectively unfreeze new token embeddings via gradient hook
        if model.gen_action_type == "action_token":
            # Most reliable method to unfreeze new token embeddings
            logger.info("Unfreezing new token embeddings via gradient hook")

            # 1. Get the input embedding layer and its weights
            input_embeddings = model.language_model.get_input_embeddings()
            input_embeddings_weight = input_embeddings.weight

            input_embeddings_weight.requires_grad = True
            # This hook is called after gradients are computed but before the optimizer uses them
            def selective_grad_hook(grad):
                # Multiply the computed gradients with our mask
                # This way, all old token gradients become 0, only new token gradients are preserved
                grad_mask = torch.zeros_like(grad)
                grad_mask[num_old_tokens:] = 1.0
                return grad * grad_mask

            input_embeddings_weight.register_hook(selective_grad_hook)
            
            logger.info(f"Only tokens from index {num_old_tokens} onwards will be updated")

    # Freeze vision transformer
    if training_args.freeze_vit:
        model.vit_model.eval()
        for param in model.vit_model.parameters():
            param.requires_grad = False
        logger.info("Froze vision transformer")


def _merge_statistics(statistics_list):
    """
    Merge multiple DatasetStatistics objects into one.

    Merge strategy:
    - mean: average across all statistics
    - std: average across all statistics
    - max: take maximum across all statistics
    - min: take minimum across all statistics
    - q01: take minimum (conservative lower bound)
    - q99: take maximum (conservative upper bound)

    Args:
        statistics_list: List of DatasetStatistics objects

    Returns:
        Merged statistics as a dict (JSON-serializable)
    """
    import numpy as np

    if len(statistics_list) == 1:
        return statistics_list[0].model_dump(mode="json")

    # Get the first statistics as template
    template = statistics_list[0].model_dump(mode="json")
    merged = {"state": {}, "action": {}}

    # Merge each modality (state, action)
    for modality in ["state", "action"]:
        if modality not in template:
            continue

        # Merge each feature key
        for feature_key in template[modality].keys():
            # Collect values from all statistics that have this feature
            all_values = {}
            for stat_key in ["mean", "std", "max", "min", "q01", "q99"]:
                all_values[stat_key] = []

            for stats in statistics_list:
                stats_dict = stats.model_dump(mode="json")
                if modality in stats_dict and feature_key in stats_dict[modality]:
                    feature_stats = stats_dict[modality][feature_key]
                    for stat_key in all_values.keys():
                        if stat_key in feature_stats:
                            all_values[stat_key].append(np.array(feature_stats[stat_key]))

            # Merge values
            merged_feature = {}
            for stat_key, values in all_values.items():
                if not values:
                    continue
                stacked = np.stack(values, axis=0)  # (N, dim)
                if stat_key == "mean":
                    merged_feature[stat_key] = np.mean(stacked, axis=0).tolist()
                elif stat_key == "std":
                    merged_feature[stat_key] = np.mean(stacked, axis=0).tolist()
                elif stat_key == "max":
                    merged_feature[stat_key] = np.max(stacked, axis=0).tolist()
                elif stat_key == "min":
                    merged_feature[stat_key] = np.min(stacked, axis=0).tolist()
                elif stat_key == "q01":
                    merged_feature[stat_key] = np.min(stacked, axis=0).tolist()
                elif stat_key == "q99":
                    merged_feature[stat_key] = np.max(stacked, axis=0).tolist()

            merged[modality][feature_key] = merged_feature

    return merged


def save_dataset_metadata(train_dataset, training_args, dataset_meta, logger):
    """
    Saves the metadata of the training dataset(s) to a JSON file.
    This function can handle raw datasets, or datasets wrapped in a ConcatDataset.

    Supports three formats:
    1. Default (nested): Preserve individual sub-dataset statistics
    2. Optional (merged): Save merged statistics + individual variants
    3. NEW (hierarchical): Save 2-level hierarchical statistics (embodiment → task)
       with {dataset_name}_variants key for inference-time variant selection
    """
    output_dir = Path(training_args.output_dir)
    exp_cfg_dir = output_dir / "experiment_cfg"
    exp_cfg_dir.mkdir(parents=True, exist_ok=True)
    if dist.get_rank() != 0:
        return

    grouped_dataset_meta_list = list(dataset_meta.items())

    for idx, grouped_dataset in enumerate(train_dataset.grouped_datasets):
        grouped_dataset_name = grouped_dataset_meta_list[idx][0]
        if not hasattr(grouped_dataset, 'dataset_metadatas'):
            continue

        specific_metadatas = grouped_dataset.dataset_metadatas

        # Serialize individual sub-dataset metadatas
        serializable_metadatas = {
            sub_dataset_name: metadata_obj.model_dump(mode="json")
            for sub_dataset_name, metadata_obj in specific_metadatas.items()
        }

        metadata_filepath = exp_cfg_dir / f"{grouped_dataset_name}_metadata.json"
        metadata_json = {}

        if os.path.exists(metadata_filepath):
            try:
                with open(metadata_filepath, "r") as f:
                    metadata_json = json.load(f)
            except json.JSONDecodeError:
                logger.info(f"Warning: Could not decode existing metadata file at {metadata_filepath}.")

        # Check for hierarchical stats or stats_sources (new format)
        has_hierarchical_stats = (
            hasattr(grouped_dataset, 'hierarchical_stats') and
            grouped_dataset.hierarchical_stats is not None
        )
        has_stats_sources = (
            hasattr(grouped_dataset, 'stats_sources') and
            grouped_dataset.stats_sources
        )

        if has_hierarchical_stats:
            # NEW: Save hierarchical metadata
            logger.info(f"Saving hierarchical metadata for '{grouped_dataset_name}'")

            hierarchical_stats = grouped_dataset.hierarchical_stats
            grouping_structure = getattr(grouped_dataset, 'grouping_structure', {})

            # Get merged metadata (use first dataset's modalities as template)
            merged_metadata = list(specific_metadatas.values())[0]

            # Build hierarchical metadata structure
            metadata_json.update({
                grouped_dataset_name: {
                    "statistics": hierarchical_stats['total']['statistics'],
                    "modalities": merged_metadata.modalities.model_dump(mode="json") if hasattr(merged_metadata, 'modalities') else {},
                    "embodiment_tag": getattr(merged_metadata, 'embodiment_tag', 'multi_embodiment'),
                    "hierarchical_stats": hierarchical_stats,
                    "grouping_structure": grouping_structure
                }
            })

            logger.info(f"✓ Hierarchical metadata saved:")
            logger.info(f"  - Total datasets: {hierarchical_stats['total']['dataset_count']}")
            logger.info(f"  - Embodiment groups: {list(hierarchical_stats['embodiment_groups'].keys())}")
            logger.info(f"  - Task datasets: {len(hierarchical_stats['task_datasets'])}")

        elif has_stats_sources:
            # NEW: Save hierarchical stats metadata (Level 1 + Level 2)
            logger.info(f"Saving hierarchical stats metadata for '{grouped_dataset_name}'")

            from configs.dataset_info import DATASET_INFO

            stats_sources = grouped_dataset.stats_sources
            stats_level = getattr(grouped_dataset, 'stats_level', 'auto')

            # === Step 1: Collect embodiment information ===
            embodiment_groups = {}  # {embodiment_name: [sub_names]}
            embodiment_tags = {}  # {embodiment_name: embodiment_tag}

            # Define priority order for registry search (prefer uni_posttrain for hierarchical datasets)
            REGISTRY_PRIORITY = ['uni_posttrain']

            for sub_name in specific_metadatas.keys():
                # Find embodiment info from DATASET_INFO with priority search
                matched_registry = None
                dataset_meta_info = None

                # First, try priority registries (e.g., uni_posttrain for hierarchical structure)
                for priority_reg in REGISTRY_PRIORITY:
                    if priority_reg in DATASET_INFO:
                        registry_datasets = DATASET_INFO[priority_reg]
                        if isinstance(registry_datasets, dict) and sub_name in registry_datasets:
                            matched_registry = priority_reg
                            dataset_meta_info = registry_datasets[sub_name]
                            break

                # If not found in priority registries, search all registries
                if not dataset_meta_info:
                    for registry_name, registry_datasets in DATASET_INFO.items():
                        if isinstance(registry_datasets, dict) and sub_name in registry_datasets:
                            matched_registry = registry_name
                            dataset_meta_info = registry_datasets[sub_name]
                            break

                # Process embodiment info if found
                if dataset_meta_info:
                    embodiment_name = dataset_meta_info.get('embodiment')
                    embodiment_tag = dataset_meta_info.get('embodiment_tag')

                    if embodiment_name:
                        embodiment_groups.setdefault(embodiment_name, []).append(sub_name)

                        # Store embodiment_tag mapping
                        if embodiment_tag:
                            embodiment_tags[embodiment_name] = embodiment_tag

            # === Step 2: Build variants (Level 1 + Level 2) ===
            variants = {}

            # Add Level 1: Task-specific variants (directly from training)
            for sub_name, meta in specific_metadatas.items():
                variants[sub_name] = {
                    **meta.model_dump(mode="json"),
                    "stats_level": "task"
                }

            # Add Level 2: Embodiment-merged variants
            for embodiment_name in embodiment_groups.keys():
                try:
                    subtask_names = embodiment_groups[embodiment_name]
                    template_meta = specific_metadatas[subtask_names[0]]

                    # Merge statistics from all subtasks under this embodiment
                    subtask_metas = [specific_metadatas[name] for name in subtask_names]
                    merged_statistics = _merge_statistics([m.statistics for m in subtask_metas])

                    # Get embodiment_tag from mapping (use template's tag if not found)
                    embodiment_tag_value = embodiment_tags.get(embodiment_name, template_meta.embodiment_tag.value)

                    variants[embodiment_name] = {
                        "statistics": merged_statistics,
                        "modalities": template_meta.modalities.model_dump(mode="json"),
                        "embodiment_tag": embodiment_tag_value,
                        "stats_level": "embodiment",
                    }

                    logger.info(f"  ✓ Level 2 (embodiment): {embodiment_name}")
                    logger.info(f"    Merged from {len(subtask_names)} subtasks: {subtask_names}")

                except Exception as e:
                    logger.warning(f"  ⚠ Failed to create embodiment variant for {embodiment_name}: {e}")

            # === Step 3: Set top-level default (first variant for backward compatibility) ===
            first_variant_name = list(specific_metadatas.keys())[0]
            first_variant_meta = specific_metadatas[first_variant_name]

            metadata_json.update({
                grouped_dataset_name: {
                    **first_variant_meta.model_dump(mode="json"),
                    "default_variant": first_variant_name,
                    "stats_level": stats_level,
                },
                f"{grouped_dataset_name}_variants": variants
            })

            logger.info(f"✓ Hierarchical stats saved:")
            logger.info(f"  - Default: {first_variant_name}")
            logger.info(f"  - Level 1 (task): {list(specific_metadatas.keys())}")
            logger.info(f"  - Level 2 (embodiment): {list(embodiment_groups.keys())}")
            logger.info(f"  - Total: {len(variants)} variants")

        else:
            # Legacy formats
            save_merged = getattr(training_args, 'save_merged_metadata', False)

            if save_merged:
                # User explicitly enabled merged metadata
                # Save both merged and individual variants (even for single dataset)
                from copy import deepcopy
                import numpy as np

                # Merge statistics
                merged_metadata = deepcopy(list(specific_metadatas.values())[0])

                # Get all modality keys (state, action, etc.)
                statistics_dict = vars(merged_metadata.statistics) if hasattr(merged_metadata.statistics, '__dict__') else {}

                for modality_key in statistics_dict.keys():
                    if modality_key.startswith('_'):
                        continue

                    modality_stats = getattr(merged_metadata.statistics, modality_key, None)
                    if modality_stats is None:
                        continue

                    # Get all feature keys (joint_position, etc.)
                    modality_stats_dict = vars(modality_stats) if hasattr(modality_stats, '__dict__') else {}

                    for feature_key in modality_stats_dict.keys():
                        if feature_key.startswith('_'):
                            continue
                        feature_stats = getattr(modality_stats, feature_key, None)
                        if feature_stats is None or not hasattr(feature_stats, 'min'):
                            continue

                        # Collect stats from all variants
                        all_mins, all_maxes = [], []
                        for metadata in specific_metadatas.values():
                            mod_stats = getattr(metadata.statistics, modality_key, None)
                            if mod_stats is None:
                                continue
                            feat_stats = getattr(mod_stats, feature_key, None)
                            if feat_stats is None:
                                continue
                            if hasattr(feat_stats, 'min') and feat_stats.min:
                                all_mins.append(np.array(feat_stats.min))
                            if hasattr(feat_stats, 'max') and feat_stats.max:
                                all_maxes.append(np.array(feat_stats.max))

                        # Merge: min of mins, max of maxes
                        if all_mins:
                            feature_stats.min = np.minimum.reduce(all_mins).tolist()
                        if all_maxes:
                            feature_stats.max = np.maximum.reduce(all_maxes).tolist()

                # Save merged + variants
                metadata_json.update({
                    grouped_dataset_name: merged_metadata.model_dump(mode="json"),
                    f"{grouped_dataset_name}_variants": serializable_metadatas
                })
                logger.info(f"Saved merged metadata + {len(specific_metadatas)} variant metadatas")
            else:
                # Default: Save individual sub-dataset metadatas (backward compatible)
                metadata_json.update({
                    grouped_dataset_name: serializable_metadatas
                })
                logger.info(f"Saved {len(specific_metadatas)} individual sub-dataset metadata(s)")

        with open(metadata_filepath, "w") as f:
            json.dump(metadata_json, f, indent=4)
        logger.info(f"Successfully saved dataset metadata to {metadata_filepath}")


def save_episode_split_manifest(
    train_dataset, validation_dataset, data_args, model_args, training_args, logger
):
    """Validate and persist the exact episode-level split used by the run."""

    train_manifests = {}
    for grouped_dataset in train_dataset.grouped_datasets:
        for sub_dataset_name, manifest in grouped_dataset.episode_split_manifest.items():
            train_manifests[manifest["namespace"]] = manifest

    validation_manifests = {}
    if validation_dataset is not None:
        for grouped_dataset in validation_dataset.grouped_datasets:
            for sub_dataset_name, manifest in grouped_dataset.episode_split_manifest.items():
                validation_manifests[manifest["namespace"]] = manifest

    output_manifest = {
        "format_version": 1,
        "validation_enabled": validation_dataset is not None,
        "validation_fraction": data_args.validation_fraction,
        "validation_seed": data_args.validation_seed,
        "temporal_sampling": {
            "action_chunk_length": model_args.action_chunk_length,
            "action_step_size": data_args.action_step_size,
            "action_target_frame_offsets": [
                (step + 1) * data_args.action_step_size
                for step in range(model_args.action_chunk_length)
            ],
            "frame_step_size_override": data_args.frame_step_size_override,
        },
        "datasets": {},
    }

    for namespace, train_manifest in train_manifests.items():
        validation_manifest = validation_manifests.get(namespace)
        if validation_dataset is not None and validation_manifest is None:
            raise RuntimeError(f"Missing validation split manifest for {namespace}")
        if validation_manifest is not None:
            for key in (
                "all_episode_indices",
                "train_episode_indices",
                "validation_episode_indices",
                "validation_fraction",
                "validation_seed",
            ):
                if train_manifest[key] != validation_manifest[key]:
                    raise RuntimeError(
                        f"Train/validation manifest mismatch for {namespace}: {key}"
                    )

        selected_train = set(train_manifest["selected_episode_indices"])
        selected_validation = (
            set(validation_manifest["selected_episode_indices"])
            if validation_manifest is not None
            else set()
        )
        overlap = sorted(selected_train.intersection(selected_validation))
        if overlap:
            raise RuntimeError(
                f"Episode leakage between train and validation for {namespace}: {overlap}"
            )

        output_manifest["datasets"][namespace] = {
            "dataset_path": train_manifest["dataset_path"],
            "all_episode_indices": train_manifest["all_episode_indices"],
            "train_episode_indices": sorted(selected_train),
            "validation_episode_indices": sorted(selected_validation),
            "train_frames": train_manifest["selected_frames"],
            "validation_frames": (
                validation_manifest["selected_frames"]
                if validation_manifest is not None
                else 0
            ),
        }
        logger.info(
            f"Verified episode split for {namespace}: "
            f"train={len(selected_train)} episodes, "
            f"validation={len(selected_validation)} episodes, overlap=0."
        )

    if dist.get_rank() == 0:
        exp_cfg_dir = Path(training_args.output_dir) / "experiment_cfg"
        exp_cfg_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = exp_cfg_dir / "episode_split.json"
        temporary_path = manifest_path.with_suffix(".json.tmp")
        with open(temporary_path, "w", encoding="utf-8") as file:
            json.dump(output_manifest, file, indent=2, ensure_ascii=False)
        os.replace(temporary_path, manifest_path)
        logger.info(f"Saved episode split manifest to {manifest_path}")


def _capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
    }


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def run_validation(
    fsdp_model,
    validation_dataset,
    validation_loader,
    validation_batches,
    validation_seed,
    optimizer_step,
    device,
    output_dir,
    logger,
    tb_writer,
):
    """Evaluate a fixed, reproducible prefix of the held-out episode stream."""

    if validation_batches <= 0:
        raise ValueError("validation_batches must be positive when validation is enabled")

    dist.barrier()
    torch.cuda.synchronize(device)
    started_at = time()
    rng_state = _capture_rng_state()
    was_training = fsdp_model.training

    # [action numerator, action denominator, CE numerator, CE denominator, batches]
    totals = torch.zeros(5, dtype=torch.float64, device=device)
    try:
        rank_seed = validation_seed + dist.get_rank()
        random.seed(rank_seed)
        np.random.seed(rank_seed % (2**32 - 1))
        torch.manual_seed(rank_seed)
        torch.cuda.manual_seed_all(rank_seed)

        validation_dataset.reset_iterators()
        validation_iterator = iter(validation_loader)
        fsdp_model.eval()

        with torch.no_grad():
            for _ in range(validation_batches):
                batch = next(validation_iterator).cuda(device).to_dict()
                with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                    loss_dict = fsdp_model(**batch)

                action_weight = (
                    batch["padded_action_mask"].sum(dtype=torch.float64)
                    if batch.get("padded_action_mask") is not None
                    else torch.tensor(
                        float(batch.get("num_gen_samples", 0)),
                        dtype=torch.float64,
                        device=device,
                    )
                )
                ce_weight = (
                    torch.tensor(
                        float(batch["packed_label_ids"].numel()),
                        dtype=torch.float64,
                        device=device,
                    )
                    if batch.get("packed_label_ids") is not None
                    else torch.zeros((), dtype=torch.float64, device=device)
                )

                totals[0] += loss_dict["action_loss"].detach().to(torch.float64) * action_weight
                totals[1] += action_weight
                totals[2] += loss_dict["und_loss"].detach().to(torch.float64) * ce_weight
                totals[3] += ce_weight
                totals[4] += 1

        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        if not torch.isfinite(totals).all():
            raise FloatingPointError(
                f"Non-finite validation aggregate at optimizer step {optimizer_step}"
            )
        if totals[1].item() <= 0:
            raise RuntimeError("Validation produced no valid action values")

        action_loss = (totals[0] / totals[1]).item()
        und_loss = (totals[2] / totals[3]).item() if totals[3].item() > 0 else 0.0
        total_loss = action_loss + und_loss
    finally:
        if was_training:
            fsdp_model.train()
        _restore_rng_state(rng_state)

    torch.cuda.synchronize(device)
    duration = torch.tensor(time() - started_at, dtype=torch.float64, device=device)
    dist.all_reduce(duration, op=dist.ReduceOp.MAX)
    metrics = {
        "loss": total_loss,
        "action_loss": action_loss,
        "und_loss": und_loss,
        "duration_seconds": duration.item(),
        "batches_per_rank": validation_batches,
        "valid_action_values": int(totals[1].item()),
    }

    if dist.get_rank() == 0:
        logger.info(
            f"validation | step: {optimizer_step:07d} | "
            f"loss: {total_loss:.6f} | act_loss: {action_loss:.6f} | "
            f"und_loss: {und_loss:.6f} | batches/rank: {validation_batches} | "
            f"time: {timedelta(seconds=int(duration.item()))}"
        )
        history_record = {"optimizer_step": optimizer_step, **metrics}
        history_path = Path(output_dir) / "validation_history.jsonl"
        with open(history_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(history_record, ensure_ascii=False) + "\n")
        if tb_writer is not None:
            tb_writer.add_scalar("validation/loss", total_loss, optimizer_step)
            tb_writer.add_scalar("validation/action_loss", action_loss, optimizer_step)
            tb_writer.add_scalar("validation/und_loss", und_loss, optimizer_step)
            tb_writer.add_scalar(
                "validation/duration_seconds", duration.item(), optimizer_step
            )
            tb_writer.flush()

    dist.barrier()
    return metrics


def write_best_validation_record(output_dir, optimizer_step, metrics):
    """Atomically record which self-contained checkpoint is best offline."""

    if dist.get_rank() != 0:
        return
    output_path = Path(output_dir)
    checkpoint_path = output_path / f"{optimizer_step:07d}"
    record = {
        "selection_metric": "validation/loss",
        "note": "Offline held-out flow-matching loss; confirm policy quality with robot rollouts.",
        "optimizer_step": optimizer_step,
        "validation_loss": metrics["loss"],
        "validation_action_loss": metrics["action_loss"],
        "validation_und_loss": metrics["und_loss"],
        "checkpoint": str(checkpoint_path.resolve()),
    }
    record_path = output_path / "best_validation.json"
    temporary_path = record_path.with_suffix(".json.tmp")
    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(record, file, indent=2, ensure_ascii=False)
    os.replace(temporary_path, record_path)


def load_best_validation_loss(output_dir, logger):
    """Restore best-metric tracking when auto-resuming in the same run directory."""

    payload = [float("inf")]
    if dist.get_rank() == 0:
        record_path = Path(output_dir) / "best_validation.json"
        if record_path.is_file():
            with open(record_path, "r", encoding="utf-8") as file:
                record = json.load(file)
            payload[0] = float(record["validation_loss"])
            logger.info(
                f"Restored best offline validation loss {payload[0]:.6f} "
                f"from {record_path}."
            )
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


# ==============================================================================
# Main Training Loop
# ==============================================================================

def main():

    device = setup_distributed()

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if not 0.0 <= data_args.validation_fraction < 1.0:
        raise ValueError(
            f"validation_fraction must be in [0, 1), got {data_args.validation_fraction}"
        )
    validation_enabled = data_args.validation_fraction > 0.0
    if validation_enabled and training_args.validation_interval <= 0:
        raise ValueError("validation_interval must be positive when validation is enabled")
    if validation_enabled and training_args.validation_batches <= 0:
        raise ValueError("validation_batches must be positive when validation is enabled")
    if training_args.gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    if training_args.logging_steps < 1 or not float(training_args.logging_steps).is_integer():
        raise ValueError("This custom loop requires logging_steps to be a positive integer")
    if training_args.save_steps < 1 or not float(training_args.save_steps).is_integer():
        raise ValueError("This custom loop requires save_steps to be a positive integer")
    logging_interval = int(training_args.logging_steps)
    save_interval = int(training_args.save_steps)

    world_size = dist.get_world_size()
    logger = setup_logging(training_args.output_dir, dist.get_rank())

    checkpoint_name = (
        "_".join(training_args.output_dir.split("/")[-2:])
        if "stage" in training_args.output_dir
        else training_args.output_dir.split("/")[-1]
    )
    tb_writer = setup_tensorboard(training_args.logging_dir, checkpoint_name, dist.get_rank())
    
    set_seed(training_args.seed)

    # Resolve checkpoint path
    resume_from, resume_model_only = resolve_checkpoint_path(training_args, logger)

    # =========================================================================
    # CRITICAL FIX: Sync action_token_num with action_chunk_length for flow matching
    # Must happen BEFORE add_special_tokens(), which depends on action_token_num.
    # =========================================================================
    if model_args.use_flow_matching:
        if model_args.action_token_num != model_args.action_chunk_length:
            logger.warning(
                f"[Flow Matching] action_token_num ({model_args.action_token_num}) != "
                f"action_chunk_length ({model_args.action_chunk_length}). "
                f"Overriding action_token_num to {model_args.action_chunk_length}."
            )
            model_args.action_token_num = model_args.action_chunk_length
        logger.info(f"[Flow Matching] action_token_num = action_chunk_length = {model_args.action_token_num}")

    language_model, vit_model, connector, llm_config, vit_config, Tokenizer, mllm_layer_names = loading_ckpt_from_pretrained(model_args, logger)

    logger.info(f"LLM Config: {llm_config}")
    logger.info(f"ViT Config: {vit_config}")

    # Setup tokenizer for model:
    tokenizer_path = model_args.mllm_path if model_args.mllm_path else model_args.llm_path
    tokenizer = Tokenizer.from_pretrained(tokenizer_path)  
    tokenizer.tokenizer_path = tokenizer_path
    tokenizer, new_token_ids, num_new_tokens, action_tokens = add_special_tokens(
        tokenizer, model_args
    )
    num_old_tokens = len(tokenizer) - num_new_tokens
    tokenizer.padding_side = "left"  
    
    logger.info(f"Tokenizer padding side: {tokenizer.padding_side}")
    logger.info(f"Tokenizer truncation side: {tokenizer.truncation_side}")

    config = BeingHConfig(
        llm_config=llm_config,
        vit_config=vit_config,
        connector_arch=model_args.connector_arch,
        template = data_args.conv_style,
        downsample_ratio = data_args.down_sample_ratio,
        force_image_size=data_args.force_image_size,
        select_layer = model_args.vision_select_layer,
        # action
        gen_action_type=model_args.gen_action_type,
        action_chunk_length=model_args.action_chunk_length,  # CRITICAL: Must match data loader!
        action_step_size=data_args.action_step_size,
        layer_select_for_action=model_args.layer_select_for_action,
        action_token_num=model_args.action_token_num,
        num_inference_timesteps=model_args.num_inference_timesteps,
        prompt_template=data_args.prompt_template,
        use_expert=model_args.use_expert,
        use_flow_matching=model_args.use_flow_matching,
        attn_mode=model_args.attn_mode,
        # New checkpoints use masked Flow Matching inputs by default. Older
        # checkpoints that do not have this field load with False in BeingHConfig.
        mask_invalid_action_dims=True,
        # MPG parameters
        use_mpg=model_args.use_mpg,
        mpg_num_projections=model_args.mpg_num_projections,
        mpg_lambda=model_args.mpg_lambda,
        mpg_use_stop_gradient=model_args.mpg_use_stop_gradient,
        mpg_refinement_iters=model_args.mpg_refinement_iters,
        mpg_gate_temperature=model_args.mpg_gate_temperature,
        # Training-Time RTC parameters
        use_training_time_rtc=model_args.use_training_time_rtc,
        simulated_delay=model_args.simulated_delay,
        rtc_delay_exp_weight=model_args.rtc_delay_exp_weight,
        use_inference_prefix_overwrite=model_args.use_inference_prefix_overwrite,
    )
    config.llm_config._attn_implementation = 'flash_attention_2'

    # Initialize model
    model = BeingH(language_model, vit_model, connector, config)
    
    # Setup embeddings
    if num_new_tokens > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
        output_embeddings = model.language_model.get_output_embeddings().weight.data
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings[-num_new_tokens:] = output_embeddings_avg
        
        model.config.llm_config.vocab_size = len(tokenizer)
        model.language_model.config.vocab_size = len(tokenizer)
    logger.info(f"Added {num_new_tokens} new tokens, initialized with average embeddings")

    """Resize position embeddings if needed."""
    logger.info(f'model.config.vision_config.image_size: {model.config.vit_config.image_size}')
    if model.config.vit_config.image_size != data_args.force_image_size:
        logger.info(f'Resizing position embedding from {model.config.vit_config.image_size} to {data_args.force_image_size}')
        patch_size = model.config.vit_config.patch_size
        model.vit_model.resize_pos_embeddings(
            old_size=model.config.vit_config.image_size,
            new_size=data_args.force_image_size,
            patch_size=patch_size
        )

        model.config.vit_config.image_size = data_args.force_image_size
    model.config.force_image_size = data_args.force_image_size
    
    # Configure gradient checkpointing
    model.language_model.config.use_cache = False
    model.vit_model.gradient_checkpointing = True
    model.vit_model.encoder.gradient_checkpointing = True
    if model_args.grad_checkpoint:
        model.language_model._set_gradient_checkpointing()
    for name, param in model.named_parameters():
        if torch.isnan(param.data).any():
            breakpoint()

    # Load dataset configuration
    with open(data_args.dataset_config_file, "r") as stream:
        dataset_meta = yaml.safe_load(stream)

    if data_args.action_step_size < 1:
        raise ValueError(
            f"action_step_size must be positive, got {data_args.action_step_size}"
        )
    if data_args.frame_step_size_override is not None:
        if data_args.frame_step_size_override < 1:
            raise ValueError(
                "frame_step_size_override must be positive, got "
                f"{data_args.frame_step_size_override}"
            )
        for group_name, group_config in dataset_meta.items():
            dataset_count = len(group_config.get("dataset_names", []))
            if dataset_count < 1:
                raise ValueError(
                    f"Dataset group {group_name!r} has no dataset_names"
                )
            group_config["frame_step_size"] = [
                data_args.frame_step_size_override
            ] * dataset_count
        logger.info(
            "Overrode anchor frame_step_size for all dataset groups: "
            f"{data_args.frame_step_size_override}"
        )
    
    # Create robot dataset config
    robot_dataset_config = RobotDatasetConfig(
        max_view_num=model_args.max_view_num,
        use_fixed_view=model_args.use_fixed_view,
        gen_action_type=model_args.gen_action_type,
        action_chunk_length=model_args.action_chunk_length,
        action_step_size=data_args.action_step_size,
        is_relative=data_args.is_relative,
        is_abstract_action=data_args.is_abstract_action,
        prompt_template=data_args.prompt_template,
        vit_dropout_prob=data_args.vit_dropout_prob,
        state_dropout_prob = data_args.state_dropout_prob,
        override_stats_path = data_args.override_stats_path,
        episode_split="train" if validation_enabled else "all",
        validation_fraction=data_args.validation_fraction,
        validation_seed=data_args.validation_seed,
    )
    
    # Create training dataset
    train_dataset = PackedDataset(
        tokenizer=tokenizer,
        template_name=data_args.conv_style,
        grouped_dataset_meta=deepcopy(dataset_meta),
        robot_config=robot_dataset_config,
        special_tokens=new_token_ids,
        force_image_size=data_args.force_image_size,
        img_patch_size=config.vit_config.patch_size,
        img_downsample_ratio=data_args.down_sample_ratio,
        expected_num_tokens=training_args.expected_num_tokens,
        max_num_tokens_per_sample=training_args.max_num_tokens_per_sample,
        max_num_tokens=training_args.max_num_tokens,
        max_buffer_size=training_args.max_buffer_size,
        prefer_buffer_before=training_args.prefer_buffer_before,
        attn_mode=model_args.attn_mode,
        local_rank=dist.get_rank(),
        world_size=world_size,
        num_workers=training_args.num_workers,
        is_train=True,
        logger=logger,
    )

    validation_dataset = None
    if validation_enabled:
        validation_robot_config = deepcopy(robot_dataset_config)
        validation_robot_config.episode_split = "validation"
        validation_robot_config.vit_dropout_prob = 0.0
        validation_robot_config.state_dropout_prob = 0.0
        validation_dataset = PackedDataset(
            tokenizer=tokenizer,
            template_name=data_args.conv_style,
            grouped_dataset_meta=deepcopy(dataset_meta),
            robot_config=validation_robot_config,
            special_tokens=new_token_ids,
            force_image_size=data_args.force_image_size,
            img_patch_size=config.vit_config.patch_size,
            img_downsample_ratio=data_args.down_sample_ratio,
            expected_num_tokens=training_args.expected_num_tokens,
            max_num_tokens_per_sample=training_args.max_num_tokens_per_sample,
            max_num_tokens=training_args.max_num_tokens,
            max_buffer_size=training_args.max_buffer_size,
            prefer_buffer_before=training_args.prefer_buffer_before,
            attn_mode=model_args.attn_mode,
            local_rank=dist.get_rank(),
            world_size=world_size,
            num_workers=0,
            is_train=False,
            logger=logger,
        )

    apply_model_freezing(model, training_args, mllm_layer_names, num_old_tokens, logger)

    """Log model parameter statistics."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"Total parameters: {total_params / 1_000_000:.2f}M")
    logger.info(f"Trainable parameters: {trainable_params / 1_000_000:.2f}M")
    logger.info(f"Trainable percentage: {100 * trainable_params / total_params:.2f}%")

    # Save dataset metadata
    save_dataset_metadata(train_dataset, training_args, dataset_meta, logger)
    save_episode_split_manifest(
        train_dataset,
        validation_dataset,
        data_args,
        model_args,
        training_args,
        logger,
    )

    # Create data loader
    train_loader = DataLoader(
        train_dataset,
        batch_size=1, 
        num_workers=training_args.num_workers,
        pin_memory=True,
        collate_fn=collate_wrapper(),
        drop_last=True,
        prefetch_factor=data_args.prefetch_factor if training_args.num_workers>0 else None,
        persistent_workers=True if training_args.num_workers>0 else False,
        multiprocessing_context='fork' if training_args.num_workers > 0 else None,  
    )

    validation_loader = None
    if validation_dataset is not None:
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=1,
            num_workers=0,
            pin_memory=True,
            collate_fn=collate_wrapper(),
            drop_last=True,
        )

    # Setup FSDP
    fsdp_config = FSDPConfig(
        sharding_strategy=training_args.sharding_strategy,
        backward_prefetch=training_args.backward_prefetch,
        cpu_offload=training_args.cpu_offload,
        num_replicate=training_args.num_replicate,
        num_shard=training_args.num_shard,
    )
    
    # Load checkpoint and wrap with FSDP
    model = FSDPCheckpoint.try_load_ckpt(resume_from, logger, model)
    fsdp_model = fsdp_wrapper(model, fsdp_config)
    
    if training_args.use_gradient_checkpoint:
        apply_activation_checkpointing(
            fsdp_model, 
            checkpoint_wrapper_fn=functools.partial(
                checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
            ), 
            check_fn=grad_checkpoint_check_fn
        )

    # Create optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=training_args.learning_rate, 
        betas=(training_args.beta1, training_args.beta2), 
        eps=training_args.eps, 
        weight_decay=training_args.weight_decay,
    )
    warmup_steps = min(training_args.max_steps*training_args.warmup_ratio, training_args.warmup_steps)
    
    if training_args.lr_scheduler == 'cosine':
        scheduler = get_cosine_with_min_lr_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=training_args.max_steps,
                min_lr=training_args.min_lr,
            )
    elif training_args.lr_scheduler == 'constant':
        scheduler = get_constant_schedule_with_warmup(
            optimizer=optimizer, num_warmup_steps=training_args.warmup_steps
        )
    else:
        raise ValueError
    
    train_step = 0
    if not resume_model_only:
        optimizer, scheduler, train_step = FSDPCheckpoint.try_load_train_state(
            resume_from, optimizer, scheduler, fsdp_config, 
        )

    fsdp_model.train()

    optimizer_step = int(train_step)
    starting_optimizer_step = optimizer_step
    if optimizer_step > training_args.max_steps:
        raise ValueError(
            f"Checkpoint step {optimizer_step} exceeds max_steps={training_args.max_steps}"
        )

    logger.info(
        f"Starting training from optimizer step {optimizer_step} "
        f"to {training_args.max_steps} (exactly "
        f"{training_args.max_steps - optimizer_step} updates remaining)."
    )
    if validation_enabled:
        logger.info(
            f"Offline validation enabled: fraction={data_args.validation_fraction}, "
            f"seed={data_args.validation_seed}, interval={training_args.validation_interval}, "
            f"batches/rank={training_args.validation_batches}."
        )

    # Rank-specific training randomness; validation temporarily replaces and restores it.
    set_seed(training_args.seed + dist.get_rank())
    optimizer.zero_grad()
    torch.cuda.reset_peak_memory_stats(device)

    interval_action_numerator = 0.0
    interval_action_denominator = 0.0
    interval_und_numerator = 0.0
    interval_und_denominator = 0.0
    interval_microbatches = 0
    interval_gen_samples = 0
    interval_und_samples = 0
    microbatches_in_update = 0
    total_norm = torch.zeros((), device=device)
    last_validation_step = None
    best_validation_loss = (
        load_best_validation_loss(training_args.output_dir, logger)
        if validation_enabled
        else float("inf")
    )

    # Start multiprocessing workers and fetch one CPU batch before validation.
    # The validation loader decodes video in the main process (num_workers=0).
    # Forking training workers after PyAV/FFmpeg has been initialized there can
    # segfault, so the order here is intentional.
    train_iterator = None
    pending_train_batch = None
    if optimizer_step < training_args.max_steps:
        train_iterator = iter(train_loader)
        pending_train_batch = next(train_iterator)

    if validation_enabled and training_args.validation_at_start:
        baseline_metrics = run_validation(
            fsdp_model=fsdp_model,
            validation_dataset=validation_dataset,
            validation_loader=validation_loader,
            validation_batches=training_args.validation_batches,
            validation_seed=data_args.validation_seed,
            optimizer_step=optimizer_step,
            device=device,
            output_dir=training_args.output_dir,
            logger=logger,
            tb_writer=tb_writer,
        )
        last_validation_step = optimizer_step
        if dist.get_rank() == 0:
            logger.info(
                f"Validation baseline at step {optimizer_step}: "
                f"{baseline_metrics['loss']:.6f}. It is not marked as a trained checkpoint."
            )

    # Exclude one-time model/data initialization and optional baseline validation
    # from ETA. Periodic validation and checkpoint pauses remain included.
    loop_start_time = time()

    dataset_name = list(dataset_meta.keys())[0] if dataset_meta else None

    def save_training_checkpoint(step):
        FSDPCheckpoint.fsdp_save_ckpt(
            ckpt_dir=training_args.output_dir,
            train_steps=step,
            model=fsdp_model,
            tokenizer=tokenizer,
            optimizer=None if training_args.save_model_only else optimizer,
            scheduler=None if training_args.save_model_only else scheduler,
            fsdp_config=fsdp_config,
            logger=logger,
            dataset_name=dataset_name,
        )
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

    while optimizer_step < training_args.max_steps:
        if pending_train_batch is not None:
            data = pending_train_batch
            pending_train_batch = None
        else:
            data = next(train_iterator)

        data = data.cuda(device).to_dict()

        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            loss_dict = fsdp_model(**data)
            action_loss = loss_dict["action_loss"]
            und_loss = loss_dict["und_loss"]
            unscaled_loss = action_loss + und_loss

        finite_loss = torch.isfinite(unscaled_loss.detach()).to(torch.int32)
        dist.all_reduce(finite_loss, op=dist.ReduceOp.MIN)
        if finite_loss.item() == 0:
            raise FloatingPointError(
                f"Non-finite training loss before optimizer step {optimizer_step + 1}"
            )

        action_weight = (
            float(data["padded_action_mask"].sum().item())
            if data.get("padded_action_mask") is not None
            else float(data.get("num_gen_samples", 0))
        )
        und_weight = (
            float(data["packed_label_ids"].numel())
            if data.get("packed_label_ids") is not None
            else 0.0
        )
        interval_action_numerator += float(action_loss.detach().float().item()) * action_weight
        interval_action_denominator += action_weight
        interval_und_numerator += float(und_loss.detach().float().item()) * und_weight
        interval_und_denominator += und_weight
        interval_microbatches += 1
        interval_gen_samples += int(data.get("num_gen_samples", 0))
        interval_und_samples += int(data.get("num_und_samples", 0))

        (unscaled_loss / training_args.gradient_accumulation_steps).backward()
        microbatches_in_update += 1
        if microbatches_in_update < training_args.gradient_accumulation_steps:
            continue

        total_norm = torch.as_tensor(
            fsdp_model.clip_grad_norm_(training_args.max_grad_norm),
            device=device,
        )
        finite_grad = torch.isfinite(total_norm.detach()).to(torch.int32)
        dist.all_reduce(finite_grad, op=dist.ReduceOp.MIN)
        if finite_grad.item() == 0:
            optimizer.zero_grad()
            raise FloatingPointError(
                f"Non-finite gradient norm before optimizer step {optimizer_step + 1}"
            )

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        microbatches_in_update = 0
        optimizer_step += 1

        if optimizer_step % logging_interval == 0:
            torch.cuda.synchronize(device)
            elapsed_time_total = time() - loop_start_time
            completed_this_run = optimizer_step - starting_optimizer_step
            avg_steps_per_sec = (
                completed_this_run / elapsed_time_total
                if elapsed_time_total > 0 and completed_this_run > 0
                else 0.0
            )
            remaining_steps = max(0, training_args.max_steps - optimizer_step)
            estimated_remaining_seconds = (
                remaining_steps / avg_steps_per_sec if avg_steps_per_sec > 0 else 0.0
            )

            aggregates = torch.tensor(
                [
                    interval_action_numerator,
                    interval_action_denominator,
                    interval_und_numerator,
                    interval_und_denominator,
                    interval_microbatches,
                    interval_gen_samples,
                    interval_und_samples,
                ],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(aggregates, op=dist.ReduceOp.SUM)
            avg_act_loss = (
                (aggregates[0] / aggregates[1]).item()
                if aggregates[1].item() > 0
                else 0.0
            )
            avg_und_loss = (
                (aggregates[2] / aggregates[3]).item()
                if aggregates[3].item() > 0
                else 0.0
            )

            mem_cache = torch.tensor(
                torch.cuda.max_memory_reserved(device) / 1024**2, device=device
            )
            dist.all_reduce(mem_cache, op=dist.ReduceOp.MAX)
            max_grad_norm = total_norm.detach().float().clone()
            dist.all_reduce(max_grad_norm, op=dist.ReduceOp.MAX)

            if dist.get_rank() == 0:
                logger.info(
                    f"step: {optimizer_step:07d}/{training_args.max_steps} | "
                    f"act_loss: {avg_act_loss:.4f} | "
                    f"und_loss: {avg_und_loss:.4f} | "
                    f"grad_norm: {max_grad_norm.item():.3f} | "
                    f"lr: {scheduler.get_last_lr()[0]:.2e} | "
                    f"steps/s: {avg_steps_per_sec:.3f} | "
                    f"ETA: {timedelta(seconds=int(estimated_remaining_seconds))} | "
                    f"max_mem: {mem_cache.item():.0f}MB"
                )

                if optimizer_step % (logging_interval * 10) == 0:
                    logger.info(
                        f"progress detail | elapsed: "
                        f"{timedelta(seconds=int(elapsed_time_total))} | "
                        f"remaining updates: {remaining_steps} | "
                        f"microbatches: {int(aggregates[4].item())} | "
                        f"num_gen: {int(aggregates[5].item())} | "
                        f"num_und: {int(aggregates[6].item())}"
                    )

                if tb_writer is not None:
                    tb_writer.add_scalar("train/loss", avg_act_loss + avg_und_loss, optimizer_step)
                    tb_writer.add_scalar("train/action_loss", avg_act_loss, optimizer_step)
                    tb_writer.add_scalar("train/und_loss", avg_und_loss, optimizer_step)
                    tb_writer.add_scalar(
                        "train/learning_rate", scheduler.get_last_lr()[0], optimizer_step
                    )
                    tb_writer.add_scalar("train/grad_norm", max_grad_norm.item(), optimizer_step)
                    tb_writer.add_scalar("progress/steps_per_second", avg_steps_per_sec, optimizer_step)
                    tb_writer.add_scalar(
                        "progress/eta_seconds", estimated_remaining_seconds, optimizer_step
                    )
                    tb_writer.add_scalar("system/max_memory_reserved_mb", mem_cache.item(), optimizer_step)

                    try:
                        unwrapped_model = (
                            fsdp_model.module if hasattr(fsdp_model, "module") else fsdp_model
                        )
                        if getattr(unwrapped_model, "use_mpg", False):
                            if getattr(unwrapped_model, "last_mpg_gate", None) is not None:
                                tb_writer.add_scalar(
                                    "train/mpg_gate",
                                    unwrapped_model.last_mpg_gate,
                                    optimizer_step,
                                )
                            if getattr(unwrapped_model, "last_mpg_transport_cost", None) is not None:
                                tb_writer.add_scalar(
                                    "train/mpg_transport_cost",
                                    unwrapped_model.last_mpg_transport_cost,
                                    optimizer_step,
                                )
                    except (AttributeError, RuntimeError):
                        pass
                    tb_writer.flush()

            interval_action_numerator = 0.0
            interval_action_denominator = 0.0
            interval_und_numerator = 0.0
            interval_und_denominator = 0.0
            interval_microbatches = 0
            interval_gen_samples = 0
            interval_und_samples = 0

        validation_metrics = None
        validation_improved = False
        if (
            validation_enabled
            and optimizer_step % training_args.validation_interval == 0
        ):
            validation_metrics = run_validation(
                fsdp_model=fsdp_model,
                validation_dataset=validation_dataset,
                validation_loader=validation_loader,
                validation_batches=training_args.validation_batches,
                validation_seed=data_args.validation_seed,
                optimizer_step=optimizer_step,
                device=device,
                output_dir=training_args.output_dir,
                logger=logger,
                tb_writer=tb_writer,
            )
            last_validation_step = optimizer_step
            if validation_metrics["loss"] < best_validation_loss:
                best_validation_loss = validation_metrics["loss"]
                validation_improved = True
                if dist.get_rank() == 0:
                    logger.info(
                        f"New best offline validation loss: {best_validation_loss:.6f} "
                        f"at step {optimizer_step}."
                    )

        periodic_checkpoint = (
            optimizer_step > training_args.save_steps_start
            and optimizer_step % save_interval == 0
        )
        best_checkpoint = (
            validation_improved and training_args.save_best_validation
        )
        if periodic_checkpoint or best_checkpoint:
            save_training_checkpoint(optimizer_step)
            if best_checkpoint:
                write_best_validation_record(
                    training_args.output_dir, optimizer_step, validation_metrics
                )
                if dist.get_rank() == 0:
                    logger.info(
                        f"Best-validation checkpoint is now "
                        f"{training_args.output_dir}/{optimizer_step:07d}"
                    )

    logger.info(
        f"Reached max_steps={training_args.max_steps} after exactly "
        f"{optimizer_step - starting_optimizer_step} optimizer updates in this run."
    )

    # Always measure the final trained state if it was not evaluated on the interval.
    if validation_enabled and last_validation_step != optimizer_step:
        validation_metrics = run_validation(
            fsdp_model=fsdp_model,
            validation_dataset=validation_dataset,
            validation_loader=validation_loader,
            validation_batches=training_args.validation_batches,
            validation_seed=data_args.validation_seed,
            optimizer_step=optimizer_step,
            device=device,
            output_dir=training_args.output_dir,
            logger=logger,
            tb_writer=tb_writer,
        )
        if validation_metrics["loss"] < best_validation_loss:
            best_validation_loss = validation_metrics["loss"]
            if training_args.save_best_validation and optimizer_step > 0:
                save_training_checkpoint(optimizer_step)
                write_best_validation_record(
                    training_args.output_dir, optimizer_step, validation_metrics
                )
                if dist.get_rank() == 0:
                    logger.info(
                        f"Final state is the new best offline checkpoint: "
                        f"{training_args.output_dir}/{optimizer_step:07d} "
                        f"(validation loss {best_validation_loss:.6f})."
                    )

    if training_args.save_last and optimizer_step > 0:

        with FSDP.state_dict_type(
            fsdp_model,
            StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(rank0_only=True, offload_to_cpu=True),
        ):
            model_state_dict = fsdp_model.state_dict()
        
        if dist.get_rank() == 0:
            logger.info("Saving model...")
            unwrapped_model = fsdp_model.module
            unwrapped_model.save_pretrained(
                training_args.output_dir,
                state_dict=model_state_dict,
                safe_serialization=False 
            )
            
            logger.info(f"✓ Model saved to {training_args.output_dir}")
            tokenizer.save_pretrained(training_args.output_dir)
        
        gc.collect()
        dist.barrier()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        logger.info(f"Final checkpoint saved at optimizer step {optimizer_step}")

    if tb_writer is not None:
        tb_writer.flush()
        tb_writer.close()

    logger.info("Done!")
    dist.destroy_process_group()

    
if __name__ == '__main__':
    main()
