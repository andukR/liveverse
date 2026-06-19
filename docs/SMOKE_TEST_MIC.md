# Microphone Smoke Test

Цель smoke-test: проверить минимальную live-цепочку без Holyrics:

```text
микрофон -> audio chunk -> Whisper -> ASR text -> NER/parser -> Bible ref -> verse text
```

Этот тест не должен отправлять слайды в Holyrics. Он проверяет, что программа
слышит микрофон и распознаёт произнесённую ссылку.

## 1. Быстрая проверка окружения

Из корня LiveVerse:

```bash
which arecord
.venv/bin/python -c "import faster_whisper; print('Whisper Python OK')"
test -d artifacts/models/bible_ner_model_clean_v1/model-best && echo "NER model OK"
```

Если `arecord` не видит нужный микрофон:

```bash
arecord -l
```

Для PulseAudio/PipeWire можно использовать `parec`:

```bash
which parec
which ffmpeg
```

## 2. Основной smoke-test

Короткая команда:

```bash
make smoke-mic
```

Полная команда, которую запускает `make smoke-mic`:

```bash
PYTHONPATH=packages/bible_parser_core/src:apps \
.venv/bin/python apps/live_scripture_presenter/live_runner.py \
  --slide-output none \
  --chunk-seconds 8 \
  --max-chunks 2 \
  --context-chunks 4 \
  --show-context \
  --ner-model artifacts/models/bible_ner_model_clean_v1/model-best
```

Во время первой записи скажите ясно:

```text
Евангелие от Иоанна, третья глава, шестнадцатый стих.
```

или коротко:

```text
Иоанна 3:16.
```

## 3. Ожидаемый результат

В терминале должно появиться что-то похожее:

```text
ASR (...): Евангелие от Иоанна третья глава шестнадцатый стих
  BIBLE_REF: ...
  SLIDE NER: Иоанн 3:16
```

Так как указан `--slide-output none`, Holyrics не будет обновляться. Но событие
считается успешным, если ссылка найдена и появился `SLIDE ...: Иоанн 3:16`.

## 4. Логи

После запуска смотреть:

```text
.cache/live_scripture_presenter/last_run.json
.cache/live_scripture_presenter/last_run.txt
```

В `last_run.json` важны поля:

- `chunks[].text` - что распознал Whisper;
- `detections[]` - что нашла NER/parser-логика;
- `slide_events[]` - какой ref был собран для слайда;
- `slide_events[].reason` - причина пропуска, если ref не отправлен.

## 5. Если ссылка не найдена

Проверить по порядку:

1. Есть ли текст в `ASR (...)`.
2. Похожа ли ASR-строка на сказанную фразу.
3. Есть ли `BIBLE_REF`.
4. Есть ли fallback `SLIDE fallback`.
5. Не указан ли неверный `--ner-model`.

Для первого smoke-test не использовать Holyrics. Holyrics проверяется отдельно:

```bash
PYTHONPATH=packages/bible_parser_core/src:apps \
.venv/bin/python apps/live_scripture_presenter/holyrics_client.py --probe
```
