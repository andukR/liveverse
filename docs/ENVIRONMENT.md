# Reproducible Environment

Цель: зафиксировать, как восстановить рабочее Python-окружение для
LiveVerse.

Для Windows 10 используйте отдельную инструкцию:

```text
docs/WINDOWS_10_INSTALLATION.md
```

## 1. Базовое окружение

Из корня проекта:

```bash
make env
```

Проверка:

```bash
make parser-test
make smoke-mic
```

## 2. Holyrics `.env`

Для Holyrics предпочтительно хранить настройки в корневом `.env` проекта:

```bash
cp .env.example .env
```

Затем заполнить:

```dotenv
HOLYRICS_HOST=127.0.0.1
HOLYRICS_API_PORT=8091
HOLYRICS_TOKEN=...
```

Проверка без вывода самого токена:

```bash
make holyrics-env
make holyrics-probe
make holyrics-test
```

## 3. ASR в локальном `.venv`

Установить LiveVerse вместе с faster-whisper:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[asr]"
```

Проверка микрофона описана в:

```text
docs/SMOKE_TEST_MIC.md
```

## 4. Системные зависимости Linux

Для записи с микрофона:

```bash
arecord
```

обычно из пакета:

```text
alsa-utils
```

Альтернативный путь через PulseAudio/PipeWire:

```bash
parec
ffmpeg
```

обычно нужны пакеты:

```text
pulseaudio-utils
ffmpeg
```

## 5. Почему `.venv` не хранится в Git

`.venv` не переносится в репозиторий, потому что это машинно-зависимая папка с
бинарниками и кэшем. Вместо этого хранятся:

- `requirements.txt`
- `requirements-asr.txt`
- `pyproject.toml`
- `docs/ENVIRONMENT.md`

Этого достаточно, чтобы восстановить окружение на другом компьютере.
