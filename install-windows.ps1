param(
    [string]$PythonCommand = "py",
    [string]$PythonVersion = "3.11"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Run-Python {
    param([string[]]$Arguments)
    if ($PythonCommand -eq "py") {
        & py "-$PythonVersion" @Arguments
    }
    else {
        & $PythonCommand @Arguments
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Команда Python завершилась с кодом $LASTEXITCODE."
    }
}

Write-Host "LiveVerse: установка для Windows 10"
Write-Host

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Создание .venv..."
    Run-Python @("-m", "venv", ".venv")
}

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
Write-Host "Установка Python-зависимостей..."
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Не удалось обновить pip." }
& $VenvPython -m pip install -e ".[asr]"
if ($LASTEXITCODE -ne 0) { throw "Не удалось установить LiveVerse." }

$ModelPath = Join-Path $PSScriptRoot "artifacts\models\bible_ner_model_clean_v1\model-best"
if (-not (Test-Path $ModelPath)) {
    throw @"
Не найдена NER-модель:
$ModelPath

Установка неполна: восстановите каталог
artifacts/models/bible_ner_model_clean_v1/model-best из официального выпуска.
"@
}

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning @"
ffmpeg не найден. Он нужен для аудио-перекрытия соседних кусков.
Установите его командой:
  winget install --id Gyan.FFmpeg -e
После установки откройте PowerShell заново и повторите этот сценарий.
"@
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Создан .env. Для Holyrics внесите в него токен API."
}

Write-Host "Проверка импортов..."
& $VenvPython -c "import faster_whisper, sounddevice, spacy, bible_parser_core, live_scripture_presenter; print('Python modules: OK')"
if ($LASTEXITCODE -ne 0) { throw "Проверка Python-модулей не прошла." }

Write-Host
Write-Host "Установка завершена."
Write-Host "Список микрофонов:"
Write-Host "  .venv\Scripts\liverse-live.exe --list-input-devices"
Write-Host "Запуск:"
Write-Host "  .\run-liverse.cmd"
