# Дообучение Being-H0.5 на Franka в фоне

Инструкция рассчитана на 2×H100, существующий venv
`/mnt/afs/L202500361/platon/.venv-beingh` и уже сконвертированный LeRobot v2.1
датасет. Исходный датасет не изменяется.

## 1. Перейти в проект и активировать окружение

Сначала перенесите на сервер обновлённую папку `Being-H-EDU` или сделайте
`git pull`, если изменения уже находятся в вашем Git-репозитории.

На сервере:

```bash
cd /mnt/afs/L202500361/platon/tutorials/Being-H-EDU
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
export FRANKA_SOURCE=/mnt/afs/L202500361/platon/my_datasets/data1_v21
export FRANKA_DATASET=/mnt/afs/L202500361/platon/my_datasets/data1_v21_beingh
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

Ожидается: `v2.1`, 43 эпизода, 39640 кадров, state 8, action 7 и
`marker: True`.

## 3. Создать локальный YAML с путём к датасету

```bash
sed "s|/path/to/franka/data1_v21_beingh|$FRANKA_DATASET|" \
  configs/posttrain/franka/franka_example.yaml \
  > configs/posttrain/franka/franka_local.yaml

grep -A2 dataset_path_overrides configs/posttrain/franka/franka_local.yaml
```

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

Smoke test успешен, если процесс сам завершился, а в конце лога есть второй
training step с loss и нет `Traceback`, `CUDA out of memory` или `NCCL error`:

```bash
tail -n 100 "$OUTPUT_ROOT/$RUN_NAME/training.log"
```

## 6. Запустить полноценное дообучение в фоне

Начальный безопасный режим для 43 эпизодов: 2000 optimizer steps, learning rate
`2e-5`, checkpoint каждые 250 шагов и финальный checkpoint.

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
  --run-name "$RUN_NAME" \
  --output-root "$OUTPUT_ROOT" \
  --master-port 29537 \
  > "$FRANKA_LOG_ROOT/$RUN_NAME.launcher.log" 2>&1 < /dev/null &

echo $! | tee "$FRANKA_LOG_ROOT/$RUN_NAME.pid"
echo "run: $RUN_NAME"
echo "log: $OUTPUT_ROOT/$RUN_NAME/training.log"
```

TensorBoard пишет данные в `logs/tensorboard`. При необходимости:

```bash
tensorboard --logdir /mnt/afs/L202500361/platon/tutorials/Being-H-EDU/logs/tensorboard \
  --host 0.0.0.0 --port 6006
```

## 7. Остановить конкретный запуск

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
