# Дообучение Being-H0.5 на Franka в фоне

Инструкция рассчитана на 2×H100, существующий venv
`/mnt/afs/L202500361/platon/.venv-beingh` и уже сконвертированный LeRobot v2.1
датасет. Исходный датасет не изменяется.

## 1. Перейти в проект и активировать окружение

Сначала перенесите на сервер обновлённую папку `Being-H-EDU` или сделайте
`git pull`, если изменения уже находятся в вашем Git-репозитории.

На сервере:

```bash
cd /mnt/afs/L202500361/platon/Beingh-shared-local/vla-being-h05/tutorials/Being-H-EDU
source /mnt/afs/L202500361/platon/.venv-beingh/bin/activate
export PYTHONPATH="$PWD"
```

Проверить новые файлы:

```bash
test -f examples/franka/prepare_franka_dataset.py && echo "OK: converter"
test -f examples/franka/train_franka_beingh.sh && echo "OK: trainer"
test -f configs/posttrain/franka/franka_example.yaml && echo "OK: config"
```

## 2. Подготовить training-копию датасета

В первой строке укажите фактический путь к вашему v2.1 датасету:

```bash
export FRANKA_SOURCE=/mnt/afs/L202500361/platon/my_datasets/data2_v21
export FRANKA_DATASET=/mnt/afs/L202500361/platon/my_datasets/data2_v21_beingh
```

Проверить источник:

```bash
test -f "$FRANKA_SOURCE/meta/info.json" && echo "OK: source info"
test -d "$FRANKA_SOURCE/data" && echo "OK: source data"
test -d "$FRANKA_SOURCE/videos" && echo "OK: source videos"
```

Один раз подготовить новый датасет:

```bash
python -u examples/franka/prepare_franka_dataset.py \
  --source "$FRANKA_SOURCE" \
  --output "$FRANKA_DATASET" \
  --video-mode symlink
```

`symlink` не копирует большие MP4. Поэтому исходную папку после этого нельзя
перемещать или удалять. Для полностью автономной копии используйте
`--video-mode copy`, но это займёт дополнительное место.

Проверить результат:

```bash
FRANKA_DATASET="$FRANKA_DATASET" python - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

root = Path(os.environ["FRANKA_DATASET"])
info = json.loads((root / "meta/info.json").read_text())
files = sorted((root / "data").glob("**/episode_*.parquet"))
df = pd.read_parquet(files[0])
print("format:", info["codebase_version"])
print("episodes / frames:", info["total_episodes"], info["total_frames"])
print("parquet files:", len(files))
print("state shape:", len(df["observation.state"].iloc[0]))
print("action shape:", len(df["action"].iloc[0]))
print("videos target:", (root / "videos").resolve())
print("marker:", (root / "meta/beingh_franka_conversion.json").is_file())
PY
```

Для текущего data2 ожидается: `v2.1`, 44 эпизода, 31836 кадров, state 8,
action 7 и
`marker: True`.

## 3. Создать локальный YAML с путём к датасету

```bash
sed "s|/path/to/franka/data1_v21_beingh|$FRANKA_DATASET|" \
  configs/posttrain/franka/franka_example.yaml \
  > configs/posttrain/franka/franka_local.yaml

grep -A2 dataset_path_overrides configs/posttrain/franka/franka_local.yaml
```

До загрузки модели можно отдельно проверить точный split:

```bash
python -u examples/franka/check_episode_split.py \
  --dataset "$FRANKA_DATASET" \
  --validation-fraction 0.1 \
  --validation-seed 42
```

Для data2 должны получиться 39 train и 5 validation эпизодов, `overlap: []`.

## 4. Указать модели и проверить зависимости

```bash
export PRETRAIN_MODEL=/mnt/afs/L202500361/platon/models/InternVL3_5-2B
export EXPERT_MODEL=/mnt/afs/L202500361/platon/models/Qwen3-0.6B
export RESUME_PATH=/mnt/afs/L202500361/platon/models/Being-H05-2B
export DATASET_CONFIG_FILE=configs/posttrain/franka/franka_local.yaml
export OUTPUT_ROOT=/mnt/afs/L202500361/platon/outputs
export FRANKA_LOG_ROOT=/mnt/afs/L202500361/platon/logs/franka

for path in "$PRETRAIN_MODEL" "$EXPERT_MODEL" "$RESUME_PATH" "$FRANKA_DATASET"; do
  test -e "$path" && echo "OK: $path" || echo "MISSING: $path"
done

python -c 'import av, torch, pandas, scipy; print("deps OK"); print(torch.__version__, torch.cuda.device_count())'
mkdir -p "$OUTPUT_ROOT" "$FRANKA_LOG_ROOT"
```

Все четыре пути должны быть `OK`, а число GPU — `2`.

## 5. Фоновый smoke test на два шага

Этот запуск проверяет чтение Parquet и обоих MP4, relative-action преобразование,
загрузку checkpoint, forward/backward и DDP на двух GPU. Финальный checkpoint для
двух шагов не сохраняется.

```bash
export RUN_NAME="franka_smoke_$(date +%Y%m%d_%H%M%S)"

nohup bash examples/franka/train_franka_beingh.sh \
  --pretrain-model "$PRETRAIN_MODEL" \
  --expert-model "$EXPERT_MODEL" \
  --resume-from "$RESUME_PATH" \
  --dataset-config "$DATASET_CONFIG_FILE" \
  --gpus 2 \
  --steps 2 \
  --workers 2 \
  --prefetch-factor 2 \
  --save-start 999999 \
  --save-steps 999999 \
  --save-last False \
  --validation-fraction 0.1 \
  --validation-interval 2 \
  --validation-batches 2 \
  --save-best-validation False \
  --run-name "$RUN_NAME" \
  --output-root "$OUTPUT_ROOT" \
  --master-port 29527 \
  -- \
  --gradient_accumulation_steps 1 \
  --logging_steps 1 \
  > "$FRANKA_LOG_ROOT/$RUN_NAME.launcher.log" 2>&1 < /dev/null &

echo $! | tee "$FRANKA_LOG_ROOT/$RUN_NAME.pid"
echo "run: $RUN_NAME"
```

После этой команды SSH-сессию можно закрывать. `nohup` не даст процессу получить
завершающий SIGHUP, а stdin уже отключён.

Смотреть launcher-лог, пока создаётся output directory:

```bash
tail -f "$FRANKA_LOG_ROOT/$RUN_NAME.launcher.log"
```

Когда появился output directory, основной лог находится здесь:

```bash
tail -f "$OUTPUT_ROOT/$RUN_NAME/training.log"
```

Проверить процесс и GPU:

```bash
ps -fp "$(cat "$FRANKA_LOG_ROOT/$RUN_NAME.pid")"
nvidia-smi
```

Smoke test успешен, если процесс сам завершился, в логе есть ровно шаги `1/2`
и `2/2`, строки `validation`, а также нет `Traceback`, `CUDA out of memory` или
`NCCL error`:

```bash
tail -n 100 "$OUTPUT_ROOT/$RUN_NAME/training.log"
```

Если окружение всё же сообщает `DataLoader worker ... Segmentation fault`,
перезапустите smoke test с `--workers 0`. Это отключает multiprocessing только
для загрузки train-данных и помогает отделить проблему PyAV/FFmpeg worker от
ошибки модели или датасета. В актуальном trainer train-workers запускаются до
первого main-process validation decode, чтобы не делать fork после
инициализации PyAV.

## 6. Запустить полноценное дообучение в фоне

Начальный режим для 44 эпизодов: 10% (5 целых эпизодов) в validation, 39 в
train, 2000 optimizer steps, learning rate `2e-5`, validation и checkpoint
каждые 250 шагов, плюс финальный checkpoint.

```bash
export RUN_NAME="franka_finetune_$(date +%Y%m%d_%H%M%S)"

nohup bash examples/franka/train_franka_beingh.sh \
  --pretrain-model "$PRETRAIN_MODEL" \
  --expert-model "$EXPERT_MODEL" \
  --resume-from "$RESUME_PATH" \
  --dataset-config "$DATASET_CONFIG_FILE" \
  --gpus 2 \
  --steps 2000 \
  --lr 2e-5 \
  --workers 2 \
  --prefetch-factor 2 \
  --save-steps 250 \
  --save-start 0 \
  --save-last True \
  --validation-fraction 0.1 \
  --validation-seed 42 \
  --validation-interval 250 \
  --validation-batches 20 \
  --validation-at-start True \
  --save-best-validation True \
  --run-name "$RUN_NAME" \
  --output-root "$OUTPUT_ROOT" \
  --master-port 29537 \
  > "$FRANKA_LOG_ROOT/$RUN_NAME.launcher.log" 2>&1 < /dev/null &

echo $! | tee "$FRANKA_LOG_ROOT/$RUN_NAME.pid"
echo "run: $RUN_NAME"
echo "log: $OUTPUT_ROOT/$RUN_NAME/training.log"
```

Точный split сразу после инициализации будет записан сюда:

```bash
cat "$OUTPUT_ROOT/$RUN_NAME/experiment_cfg/episode_split.json"
```

В файле должно быть `39` train episode, `5` validation episode и ни одного
совпадающего номера. Код также проверяет это сам и останавливает запуск при
пересечении.

## 7. Следить за обучением, валидацией и ETA

Основные строки в реальном времени:

```bash
tail -f "$OUTPUT_ROOT/$RUN_NAME/training.log"
```

Краткая выборка только полезных метрик:

```bash
grep -E 'step:|validation \||New best|Best-validation|Reached max_steps|Traceback|CUDA out of memory|NCCL' \
  "$OUTPUT_ROOT/$RUN_NAME/training.log"
```

В строке `step` выводятся усреднённые `act_loss`, `grad_norm`, learning rate,
`steps/s`, оставшееся время `ETA` и пиковая GPU-память. ETA считается по
реальным завершённым optimizer updates и уже прошедшим паузам на validation и
checkpoint; после первого validation-цикла оценка становится точнее.

Строка `validation` использует один и тот же фиксированный набор эпизодов,
батчей, flow-matching noise и timestep при каждом измерении. Поэтому значения
между шагами сопоставимы. Вся история также сохраняется построчно в
`validation_history.jsonl`. Лучший offline checkpoint указан в:

```bash
cat "$OUTPUT_ROOT/$RUN_NAME/best_validation.json"
```

Это лучший checkpoint по held-out flow-matching loss, а не доказательство
успешного выполнения задачи роботом. Итоговую модель нужно сравнить с ним через
безопасные rollouts на Franka.

## 8. Второй эксперимент: каждый второй кадр, 3000 шагов

Этот режим не переписывает датасет или YAML. `--temporal-stride 2` делает сразу
две связанные вещи:

- только каждый второй кадр может стать началом training sample;
- 16 action targets соответствуют будущим кадрам `+2, +4, ..., +32`.

При 15 FPS action chunk тем самым покрывает примерно 2.13 секунды, сохраняя
привычные для Being-H 16 action tokens.

После обновления репозитория проверить наличие нового параметра:

```bash
bash examples/franka/train_franka_beingh.sh --help | grep temporal-stride
```

Сначала выполнить smoke test новой выборки:

```bash
export RUN_NAME="data2_stride2_smoke_$(date +%Y%m%d_%H%M%S)"

nohup bash examples/franka/train_franka_beingh.sh \
  --pretrain-model "$PRETRAIN_MODEL" \
  --expert-model "$EXPERT_MODEL" \
  --resume-from "$RESUME_PATH" \
  --dataset-config "$DATASET_CONFIG_FILE" \
  --gpus 2 \
  --steps 2 \
  --temporal-stride 2 \
  --workers 2 \
  --prefetch-factor 2 \
  --save-start 999999 \
  --save-steps 999999 \
  --save-last False \
  --validation-fraction 0.1 \
  --validation-seed 42 \
  --validation-interval 2 \
  --validation-batches 2 \
  --validation-at-start True \
  --save-best-validation False \
  --run-name "$RUN_NAME" \
  --output-root "$OUTPUT_ROOT" \
  --master-port 29547 \
  -- --gradient_accumulation_steps 1 --logging_steps 1 \
  > "$FRANKA_LOG_ROOT/$RUN_NAME.launcher.log" 2>&1 < /dev/null &

echo $! | tee "$FRANKA_LOG_ROOT/$RUN_NAME.pid"
```

В launcher/training log должны присутствовать:

```text
Temporal sampling: anchor step=2 | action step=2 | chunk=16
target frame offsets=[2, 4, ..., 32]
```

После успешного smoke test запустить полный эксперимент заново от исходного
Being-H0.5 checkpoint:

```bash
export RUN_NAME="data2_stride2_3000_$(date +%Y%m%d_%H%M%S)"
echo "$RUN_NAME" | tee "$FRANKA_LOG_ROOT/latest_run.txt"

nohup bash examples/franka/train_franka_beingh.sh \
  --pretrain-model "$PRETRAIN_MODEL" \
  --expert-model "$EXPERT_MODEL" \
  --resume-from "$RESUME_PATH" \
  --dataset-config "$DATASET_CONFIG_FILE" \
  --gpus 2 \
  --steps 3000 \
  --lr 2e-5 \
  --temporal-stride 2 \
  --workers 2 \
  --prefetch-factor 2 \
  --save-steps 250 \
  --save-start 0 \
  --save-last True \
  --validation-fraction 0.1 \
  --validation-seed 42 \
  --validation-interval 250 \
  --validation-batches 20 \
  --validation-at-start True \
  --save-best-validation True \
  --run-name "$RUN_NAME" \
  --output-root "$OUTPUT_ROOT" \
  --master-port 29557 \
  > "$FRANKA_LOG_ROOT/$RUN_NAME.launcher.log" 2>&1 < /dev/null &

echo $! | tee "$FRANKA_LOG_ROOT/$RUN_NAME.pid"
```

Точные параметры выборки сохраняются вместе со split:

```bash
cat "$OUTPUT_ROOT/$RUN_NAME/experiment_cfg/episode_split.json"
```

В `temporal_sampling` ожидаются `action_chunk_length: 16`,
`action_step_size: 2`, targets `[2, 4, ..., 32]` и
`frame_step_size_override: 2`.

TensorBoard пишет `train/*`, `validation/*`, `progress/*` и `system/*` в
`logs/tensorboard`. При необходимости:

```bash
tensorboard --logdir /mnt/afs/L202500361/platon/Beingh-shared-local/vla-being-h05/tutorials/Being-H-EDU/logs/tensorboard \
  --host 0.0.0.0 --port 6006
```

### Зачем здесь validation, если его нет в официальном Being-H trainer

Offline validation не является обязательной частью алгоритма VLA. В
foundation-model репозиториях обучение часто идёт как step-based streaming по
смеси датасетов, а главным критерием остаётся success rate в симуляции или на
роботе. Такой подход виден в fine-tune коде
[OpenVLA](https://github.com/openvla/openvla/blob/main/vla-scripts/finetune.py)
и в инструкции по rollout evaluation
[OpenPI](https://github.com/Physical-Intelligence/openpi/blob/main/README.md).

Но для маленького однозадачного набора из 44 демонстраций held-out эпизоды
полезны как ранняя диагностика утечки данных, расходимости и переобучения.
Официальный [ACT](https://github.com/tonyzhaozh/act/blob/main/imitate_episodes.py)
выбирает `policy_best.ckpt` по validation loss, а
[Diffusion Policy](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/workspace/train_diffusion_unet_hybrid_workspace.py)
считает и validation loss, и rollout-метрики. Поэтому здесь реализованы оба
уровня ответственности: offline validation для контроля обучения и отдельная
обязательная rollout-проверка для оценки реального качества политики.

## 8. Остановить конкретный запуск

Сначала мягко остановить launcher и его непосредственные дочерние процессы:

```bash
export RUN_NAME=имя_нужного_запуска
export TRAIN_PID="$(cat "$FRANKA_LOG_ROOT/$RUN_NAME.pid")"
pkill -TERM -P "$TRAIN_PID" 2>/dev/null || true
kill -TERM "$TRAIN_PID" 2>/dev/null || true
```

После этого проверьте `nvidia-smi`. Не используйте `pkill python`, поскольку он
может остановить чужие процессы на сервере.

## Что именно получает модель

- State: абсолютные xyz и axis-angle end-effector плюс две позиции пальцев.
- Dataset action: абсолютная следующая Cartesian pose плюс gripper.
- Training action: загрузчик с `--is_relative True` переводит все 16 будущих
  pose в систему координат текущего end-effector.
- Unified slots совпадают с предобучением Franka/LIBERO: state `0:6`, gripper
  `44:46`; action `0:6`, gripper `18:19`; embodiment projector ID `0`.

Action horizon равен `16 / 15 ≈ 1.07` секунды. На физическом роботе выход нельзя
передавать прямо в torque interface: его нужно преобразовать из относительной
pose в world target и отдать безопасному Cartesian/IK-контроллеру.

## Аудит data1/data2 по исходным MCAP

Если есть подозрение, что наборы перепутаны, сравните SHA-256 из
`episode_mapping.json` с реальными исходными MCAP. Имена каталогов при этом не
используются как доказательство.

```bash
python -u examples/franka/audit_franka_datasets.py \
  --source data1=/полный/путь/до/исходного_data1 \
  --source data2=/полный/путь/до/исходного_data2 \
  --converted data1_v21=/полный/путь/до/data1_v21 \
  --converted data1_beingh=/полный/путь/до/data1_v21_beingh \
  --converted data2_v21=/полный/путь/до/data2_v21 \
  --hash-workers 4 \
  --json-output /mnt/afs/L202500361/platon/logs/franka/dataset_audit.json
```

В конце для каждого сконвертированного набора будет одна из строк:

- `MATCH`: все эпизоды относятся к одному указанному source;
- `MIXED`: внутри датасета присутствуют эпизоды из разных source;
- `AMBIGUOUS`: одинаковые MCAP присутствуют в нескольких source;
- `INCOMPLETE`: часть MCAP не найдена;
- `NO_MAPPING`: отсутствует `episode_mapping.json`.
