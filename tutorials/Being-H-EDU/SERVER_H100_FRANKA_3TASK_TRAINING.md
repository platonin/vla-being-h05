# Обучение Being-H0.5 на трёх задачах Franka

Три LeRobot v2.1 датасета остаются отдельными. Loader строит из них единый
индекс, перемешивает его для каждой эпохи и делит между GPU. Так как в каждом
наборе 44 эпизода сопоставимой длительности, смесь будет близка к 1:1:1.

## 1. Обновить проект и активировать venv

~~~bash
cd /mnt/afs/L202500361/platon/Beingh-shared-local/vla-being-h05
git pull

cd tutorials/Being-H-EDU
source /mnt/afs/L202500361/platon/.venv-beingh/bin/activate
export PYTHONPATH="$PWD"
~~~

Проверить новые файлы:

~~~bash
test -f configs/posttrain/franka/franka_3tasks.yaml && echo "OK: multitask config"
grep -n 'franka.data4\|franka.data3\|franka.data1_fast' configs/dataset_info.py
~~~

## 2. Проверить три датасета

~~~bash
export TASK1=/mnt/afs/L202500361/platon/my_datasets/data4_v21_beingh
export TASK2=/mnt/afs/L202500361/platon/my_datasets/data3_v21_beingh
export TASK3=/mnt/afs/L202500361/platon/my_datasets/data1_v21_fast_beingh

python - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

roots = [Path(os.environ[f"TASK{i}"]) for i in range(1, 4)]
assert len({root.name for root in roots}) == 3, "Dataset basenames must be unique"
reports = []

for root in roots:
    info_path = root / "meta/info.json"
    tasks_path = root / "meta/tasks.jsonl"
    marker_path = root / "meta/beingh_franka_conversion.json"
    for required in (info_path, tasks_path, marker_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    info = json.loads(info_path.read_text())
    parquet_files = sorted((root / "data").glob("**/episode_*.parquet"))
    if not parquet_files:
        raise RuntimeError(f"No episode parquet files in {root}")
    df = pd.read_parquet(parquet_files[0])
    tasks = [
        json.loads(line)
        for line in tasks_path.read_text().splitlines()
        if line.strip()
    ]
    task_texts = tuple(
        str(item["task"]).strip()
        for item in tasks
        if str(item.get("task", "")).strip()
    )
    cameras = tuple(sorted(
        key for key in info.get("features", {})
        if key.startswith("observation.images.")
    ))
    report = {
        "root": str(root),
        "format": info.get("codebase_version"),
        "episodes": info.get("total_episodes"),
        "frames": info.get("total_frames"),
        "fps": info.get("fps"),
        "state_dim": len(df["observation.state"].iloc[0]),
        "action_dim": len(df["action"].iloc[0]),
        "cameras": cameras,
        "task_texts": task_texts,
    }
    reports.append(report)
    print(json.dumps(report, ensure_ascii=False, indent=2))

for report in reports:
    assert report["format"] == "v2.1", report
    assert report["episodes"] == 44, report
    assert report["state_dim"] == 8, report
    assert report["action_dim"] == 7, report
    assert report["task_texts"], report

assert len({report["fps"] for report in reports}) == 1, "FPS mismatch"
assert len({report["cameras"] for report in reports}) == 1, "Camera-key mismatch"
assert len({report["task_texts"] for report in reports}) == 3, "Task texts are not distinct"
print("\nALL THREE DATASETS ARE STRUCTURALLY COMPATIBLE")
PY
~~~

Прочитайте напечатанные tasks: у наборов должны быть три правильные и
различимые инструкции. Во время инференса используйте те же формулировки.

Проверить episode-level split:

~~~bash
for DATASET in "$TASK1" "$TASK2" "$TASK3"; do
  python -u examples/franka/check_episode_split.py \
    --dataset "$DATASET" \
    --validation-fraction 0.1 \
    --validation-seed 42
done
~~~

Для каждого набора ожидается 39 train и 5 validation эпизодов без пересечения:
в сумме 117 train и 15 validation.

## 3. Указать модели и директории

~~~bash
export PRETRAIN_MODEL=/mnt/afs/L202500361/platon/models/InternVL3_5-2B
export EXPERT_MODEL=/mnt/afs/L202500361/platon/models/Qwen3-0.6B
export RESUME_PATH=/mnt/afs/L202500361/platon/models/Being-H05-2B
export DATASET_CONFIG_FILE=configs/posttrain/franka/franka_3tasks.yaml
export OUTPUT_ROOT=/mnt/afs/L202500361/platon/outputs
export FRANKA_LOG_ROOT=/mnt/afs/L202500361/platon/logs/franka

mkdir -p "$OUTPUT_ROOT" "$FRANKA_LOG_ROOT"

for PATH_TO_CHECK in \
  "$PRETRAIN_MODEL" \
  "$EXPERT_MODEL" \
  "$RESUME_PATH" \
  "$TASK1" \
  "$TASK2" \
  "$TASK3"; do
  test -e "$PATH_TO_CHECK" && echo "OK: $PATH_TO_CHECK" || echo "MISSING: $PATH_TO_CHECK"
done
~~~

## 4. Stride

Два параметра управляют разными выборками:

- frame_step_size: 1 — каждый кадр может быть anchor обучающего примера;
- action_step_size: 1 — action targets берутся из кадров +1 ... +16.

При 15 FPS chunk из 16 actions покрывает около 1.07 секунды. Новые
демонстрации записаны быстрее и без длинных простоев, поэтому в первом запуске
не используем --temporal-stride 2.

## 5. Smoke test

~~~bash
export RUN_NAME="franka_3tasks_stride1_smoke_$(date +%Y%m%d_%H%M%S)"

nohup bash examples/franka/train_franka_beingh.sh \
  --pretrain-model "$PRETRAIN_MODEL" \
  --expert-model "$EXPERT_MODEL" \
  --resume-from "$RESUME_PATH" \
  --dataset-config "$DATASET_CONFIG_FILE" \
  --gpus 2 \
  --steps 5 \
  --action-chunk-length 16 \
  --frame-step-size 1 \
  --action-step-size 1 \
  --workers 2 \
  --prefetch-factor 2 \
  --save-start 999999 \
  --save-steps 999999 \
  --save-last False \
  --validation-fraction 0.1 \
  --validation-seed 42 \
  --validation-interval 5 \
  --validation-batches 6 \
  --validation-at-start True \
  --save-best-validation False \
  --run-name "$RUN_NAME" \
  --output-root "$OUTPUT_ROOT" \
  --master-port 29567 \
  -- --gradient_accumulation_steps 1 --logging_steps 1 \
  > "$FRANKA_LOG_ROOT/$RUN_NAME.launcher.log" 2>&1 < /dev/null &

echo $! | tee "$FRANKA_LOG_ROOT/$RUN_NAME.pid"
echo "$RUN_NAME" | tee "$FRANKA_LOG_ROOT/latest_3tasks_run.txt"
~~~

Смотреть лог:

~~~bash
tail -f "$FRANKA_LOG_ROOT/$RUN_NAME.launcher.log"
~~~

В логе должны быть перечислены три Preparing Dataset, а temporal sampling:

~~~text
anchor step=1 | action step=1 | chunk=16
target frame offsets=[1, 2, ..., 16]
~~~

Smoke test должен закончиться на шаге 5 без Traceback, CUDA out of memory,
NCCL error и ошибок декодирования видео.

## 6. Полное обучение: 6000 optimizer steps

В равной смеси каждая задача занимает примерно треть sample slots. Поэтому
6000 общих optimizer steps дают каждой задаче примерно столько же обучающих
примеров, сколько около 2000 шагов сопоставимого однозадачного запуска. Это
близко к запуску, где лучший checkpoint был около шага 1750. Прежние 3000 шагов
компенсировали медленные демонстрации и stride 2, поэтому автоматически
умножать их на три здесь не нужно.

~~~bash
export RUN_NAME="franka_3tasks_stride1_6000_$(date +%Y%m%d_%H%M%S)"

nohup bash examples/franka/train_franka_beingh.sh \
  --pretrain-model "$PRETRAIN_MODEL" \
  --expert-model "$EXPERT_MODEL" \
  --resume-from "$RESUME_PATH" \
  --dataset-config "$DATASET_CONFIG_FILE" \
  --gpus 2 \
  --steps 6000 \
  --lr 2e-5 \
  --action-chunk-length 16 \
  --frame-step-size 1 \
  --action-step-size 1 \
  --workers 2 \
  --prefetch-factor 2 \
  --save-steps 500 \
  --save-start 0 \
  --save-last True \
  --validation-fraction 0.1 \
  --validation-seed 42 \
  --validation-interval 500 \
  --validation-batches 30 \
  --validation-at-start True \
  --save-best-validation True \
  --run-name "$RUN_NAME" \
  --output-root "$OUTPUT_ROOT" \
  --master-port 29577 \
  > "$FRANKA_LOG_ROOT/$RUN_NAME.launcher.log" 2>&1 < /dev/null &

echo $! | tee "$FRANKA_LOG_ROOT/$RUN_NAME.pid"
echo "$RUN_NAME" | tee "$FRANKA_LOG_ROOT/latest_3tasks_run.txt"
~~~

Validation и periodic checkpoint совпадают по шагам, поэтому newly-best
checkpoint не создаёт ещё одну копию на дополнительном шаге.

## 7. Контроль обучения

~~~bash
tail -f "$OUTPUT_ROOT/$RUN_NAME/training.log"
~~~

~~~bash
grep -E 'Preparing Dataset|Temporal sampling|step:|validation \||New best|Reached max_steps|Traceback|CUDA out of memory|NCCL' \
  "$OUTPUT_ROOT/$RUN_NAME/training.log"
~~~

Проверить сохранённый split:

~~~bash
cat "$OUTPUT_ROOT/$RUN_NAME/experiment_cfg/episode_split.json"
~~~

В datasets должны быть три записи, в каждой 39 train и 5 validation
эпизодов. Лучший offline checkpoint:

~~~bash
cat "$OUTPUT_ROOT/$RUN_NAME/best_validation.json"
~~~

Aggregate validation loss помогает выбрать checkpoint, но не гарантирует успех
всех трёх задач. После обучения каждую инструкцию нужно проверить отдельными
rollout с одинаковым числом попыток.
