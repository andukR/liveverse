# LiVerse

LiVerse слушает живую русскую речь, распознаёт ссылки на Библию, находит
текст стихов в локальной базе и выводит слайд через собственный web-экран или
Holyrics.

Текущая версия: **1.0.1**.

Первый стабильный выпуск включает распознавание русской речи, выделение и
нормализацию библейских ссылок, локальный текст Синодального перевода и вывод
слайдов через web-экран LiVerse или Holyrics.

## Windows 10

### Что потребуется

- 64-разрядная Windows 10;
- Python 3.11 x64;
- Git;
- `ffmpeg`;
- интернет при установке и первом запуске Whisper.

### Установка

Откройте PowerShell:

```powershell
git clone https://github.com/andukR/liverse.git
cd liverse
powershell -ExecutionPolicy Bypass -File .\install-windows.ps1
```

Если установщик сообщает, что отсутствует `ffmpeg`:

```powershell
winget install --id Gyan.FFmpeg -e
```

После установки закройте PowerShell, откройте снова и повторите
`install-windows.ps1`.

Показать доступные микрофоны:

```powershell
.\.venv\Scripts\liverse-live.exe --list-input-devices
```

Запустить операторское меню:

```powershell
.\run-liverse.cmd
```

При первом запуске `faster-whisper` скачает модель `small`. Затем она останется
в локальном кэше и для обычного распознавания интернет не потребуется.

> Важно: устанавливаемый выпуск должен содержать каталог
> `artifacts/models/bible_ner_model_clean_v1/model-best`. Без него LiVerse
> остановится с понятным сообщением.

## Linux

Создать окружение:

```bash
make env
```

Запустить операторское меню:

```bash
make liverse
```

Запустить минимальный режим подтверждения на телефоне:

```bash
make live-approval
```

Ноутбук должен быть подключён к точке доступа Android. После запуска LiVerse
откроет крупный QR-код с белыми полями в `eog` и тот же пульт в браузере
ноутбука. Найденная ссылка попадёт в Holyrics только после нажатия `Принять`
на телефоне или ноутбуке. В нижней части пульта можно вручную ввести или
полностью заменить ссылку; названия 66 книг предлагаются автоматически, а
глава и стих проверяются по `rst.json`.

На Linux по умолчанию используется `arecord`. Переносимый вариант записи,
одинаковый для Linux и Windows:

```bash
make liverse LIVERSE_ARGS="-- --record-method sounddevice"
```

## Структура

```text
apps/live_scripture_presenter/      live runtime and Holyrics/web outputs
packages/bible_parser_core/         parser, Bible data, regression/eval tools
artifacts/models/                    trained spaCy NER models
docs/                               installation, operation, and data provenance
```

Полные транскрипты и обучающие выборки NER не публикуются. Они хранятся
локально в игнорируемом каталоге `packages/bible_parser_core/data/eval/`.
Репозиторий содержит готовую модель, инструменты и компактные регрессионные
тесты.

Импортировать выбранный фрагмент из live-лога в локальный обучающий набор:

```bash
make live-ner-import
```

Инструмент предложит дату и время запуска, покажет чанки, попросит выделить
точный участок `BIBLE_REF` и подтвердить правильную ссылку. При вводе ссылки
доступно автодополнение названий книг по клавише `Tab`.

## Проверка разработчиком

```bash
make parser-test
```

Пересобрать текст Библии из локального клона `bibleonline/rst`:

```bash
.venv/bin/python \
  packages/bible_parser_core/tools/build_rst_from_bibleonline.py
```

Внести документированное ручное исправление и пересобрать `rst.json`:

```bash
make bible-edit REF='3 Иоанна 1:10-11'
```

Команда сохраняет исходный текст, исправленный текст, причину и источник
проверки в `rst_overrides.json`. Редактировать итоговый `rst.json` вручную не
следует: это автоматически создаваемый файл, и прямая правка будет потеряна
при следующей сборке.

Происхождение и условия публикации данных описаны в
[`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) и
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

```bash
PYTHONPATH=packages/bible_parser_core/src:apps \
.venv/bin/python apps/live_scripture_presenter/live_runner.py --help
```

## Проверка микрофона

Инструкция: `docs/SMOKE_TEST_MIC.md`.

```text
microphone -> Whisper -> parser -> Bible reference -> verse text
```

```bash
make smoke-mic
```

## Holyrics

Скопируйте `.env.example` в `.env` и заполните:

```dotenv
HOLYRICS_HOST=127.0.0.1
HOLYRICS_API_PORT=8091
HOLYRICS_TOKEN=
HOLYRICS_THEME=
```

Check the API server:

```bash
make holyrics-env
make holyrics-probe
```

Run live mode with Holyrics output:

```bash
make live
```
