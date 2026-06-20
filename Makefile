PYTHON ?= .venv/bin/python
PYTHONPATH := packages/bible_parser_core/src:apps
NER_MODEL ?= artifacts/models/bible_ner_model_clean_v1/model-best
OLD_NER_MODEL ?= artifacts/models/bible_ner_model/model-best
HOLDOUT_CASES ?= packages/bible_parser_core/data/eval/live_replay_holdout.json
HOLDOUT_CANDIDATES_ARGS ?=
HOLDOUT_REVIEW_ARGS ?=
HOLDOUT_ITERATE_REVIEW_ARGS ?= --resume-edit-position
HOLDOUT_REPLAY_START ?= 1
HOLDOUT_REPLAY_LIMIT ?= 0
HOLDOUT_ITERATE_START ?= $(HOLDOUT_REPLAY_START)
HOLDOUT_ITERATE_LIMIT ?= $(HOLDOUT_REPLAY_LIMIT)
WINDOW_DIAG_ARGS ?= --limit 1 --offsets=-8,0,8 --download --download-full-audio
WINDOW_DIAG_START ?= 1
WINDOW_DIAG_OFFSETS ?= -12,-8,-4,0,4,8,12
REPLAY_NER_SUGGESTIONS ?= packages/bible_parser_core/data/eval/spacy_train_replay_suggestions.json
LIVE_NER_SUGGESTIONS ?= .cache/live_scripture_presenter/ner_training_queue.json
RODNIK_SYNC_DIR ?= ../bible_parser_cli
RODNIK_SYNC_PYTHON ?= .venv/bin/python
RODNIK_SYNC_SCRIPT ?= sync_rodnik_transcripts.py
RODNIK_SYNC_ARGS ?= --max-videos 1 --methods api,yt-dlp --delay 0
RODNIK_WHISPER_SYNC_ARGS ?= --max-videos 1 --methods whisper --retry-skipped --delay 0
BIBLE_EDIT_ARGS ?=
LIVERSE_ARGS ?= $(LIVEVERSE_ARGS)

.PHONY: env help parser-test smoke-mic live live-approval liverse liveverse live-asr-book-errors live-ner-import live-ner-review holyrics-env holyrics-probe holyrics-test bible-edit replay-sample replay-audio replay-audio-download replay-compare replay-holdout-clean replay-holdout-old replay-holdout-compare replay-holdout-analyze replay-holdout-analize replay-holdout-window-diagnose replay-holdout-window-diagnose-case holdout-candidates holdout-review holdout-review-edit holdout-review-errors holdout-iterate replay-ner-suggestions replay-ner-review sync-rodnik-dry-run sync-rodnik-transcripts sync-rodnik-whisper-skipped-dry-run sync-rodnik-whisper-skipped clean-training-data ner-docbins train-ner-clean

help:
	@echo "Targets:"
	@echo "  make env             create/update .venv dependencies"
	@echo "  make parser-test     run parser regression suite"
	@echo "  make smoke-mic       microphone -> Whisper -> NER smoke-test, no slides"
	@echo "  make live            live microphone mode, sends slides to Holyrics"
	@echo "  make live-approval   live mode with phone approval before Holyrics"
	@echo "  make liverse         operator menu for LiVerse live mode"
	@echo "  make live-asr-book-errors analyze live logs for likely ASR book-name distortions"
	@echo "  make live-ner-import import selected chunks from a dated live log into local NER training data"
	@echo "  make live-ner-review review live ner_incomplete_span training suggestions"
	@echo "  make bible-edit REF='3 Иоанна 1:10-11' record a Bible correction and rebuild rst.json"
	@echo "  make holyrics-env    show Holyrics config source without printing token"
	@echo "  make holyrics-probe  check Holyrics API server"
	@echo "  make holyrics-test   send one test slide to Holyrics"
	@echo "  make replay-sample   build suspicious positive case sample for audio replay"
	@echo "  make replay-audio    replay local cached audio snippets, no downloads"
	@echo "  make replay-audio-download replay snippets and download missing YouTube audio with yt-dlp"
	@echo "  make replay-compare  compare clean vs old replay reports"
	@echo "  make replay-holdout-clean replay manually reviewed holdout with clean NER"
	@echo "  make replay-holdout-old replay manually reviewed holdout with old baseline NER"
	@echo "  make replay-holdout-compare compare clean vs old holdout replay reports"
	@echo "  make replay-holdout-analyze classify holdout replay errors and extra refs"
	@echo "  make replay-holdout-window-diagnose try shifted audio windows for current errors"
	@echo "  make replay-holdout-window-diagnose-case WINDOW_DIAG_START=N diagnose one case by review position"
	@echo "  make holdout-candidates build non-training transcript candidates for manual holdout review"
	@echo "  make holdout-review review candidates and append verified holdout cases"
	@echo "  make holdout-review-edit review and edit existing holdout cases"
	@echo "  make holdout-review-errors edit only cases from holdout error analysis"
	@echo "  make holdout-iterate run holdout replay, analyze, then review current errors"
	@echo "                        use HOLDOUT_ITERATE_START=N for a new batch"
	@echo "  make replay-ner-suggestions build NER suggestions from replay misses"
	@echo "  make replay-ner-review review replay NER suggestions"
	@echo "  make sync-rodnik-dry-run inspect missing Rodnik transcripts without downloading"
	@echo "  make sync-rodnik-transcripts download missing Rodnik transcripts via existing sync"
	@echo "  make sync-rodnik-whisper-skipped-dry-run inspect skipped videos for Whisper"
	@echo "  make sync-rodnik-whisper-skipped transcribe skipped Rodnik videos via Whisper audio"
	@echo "  make clean-training-data build clean/quarantine splits from raw manual data"
	@echo "  make ner-docbins     convert clean training JSON to spaCy train/dev DocBin files"
	@echo "  make train-ner-clean train spaCy NER model from clean DocBin files"

env:
	test -d .venv || python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

parser-test:
	env PYTHONPATH=packages/bible_parser_core/src \
	$(PYTHON) packages/bible_parser_core/tools/run_parser_regressions.py

smoke-mic:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/live_runner.py \
		--slide-output none \
		--chunk-seconds 8 \
		--max-chunks 2 \
		--context-chunks 4 \
		--show-context \
		--ner-model $(NER_MODEL)

live:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/live_runner.py \
		--chunk-seconds 8 \
		--context-chunks 4 \
		--show-context \
		--ner-model $(NER_MODEL) \
		$(LIVE_ARGS)

live-approval:
	$(MAKE) live LIVE_ARGS="--approval-mode web --approval-open-qr --approval-open-browser $(LIVE_ARGS)"

liverse:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/liveverse_cli.py \
		--ner-model $(NER_MODEL) \
		$(LIVERSE_ARGS); status=$$?; test $$status -eq 130 || exit $$status

liveverse: liverse

live-asr-book-errors:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/tools/analyze_live_asr_books.py $(LIVE_ASR_ANALYZE_ARGS)

live-ner-import:
	cd packages/bible_parser_core/tools && \
	env PYTHONPATH=../src \
	../../../$(PYTHON) review_ner_suggestions.py \
		--import-live-log \
		--live-log-dir ../../../.cache/live_scripture_presenter \
		$(LIVE_NER_IMPORT_ARGS)

live-ner-review:
	cd packages/bible_parser_core/tools && \
	env PYTHONPATH=../src \
	../../../$(PYTHON) review_ner_suggestions.py \
		--suggestions ../../../$(LIVE_NER_SUGGESTIONS) \
		--state ../../../.cache/live_scripture_presenter/.live_ner_review_state.json

bible-edit:
	env PYTHONPATH=packages/bible_parser_core/src \
	$(PYTHON) packages/bible_parser_core/tools/edit_bible_text.py $(REF) $(BIBLE_EDIT_ARGS)

holyrics-env:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) -c "import os; from pathlib import Path; from live_scripture_presenter.live_runner import DEFAULT_ENV_PATH, default_holyrics_url, env_setting; print(f'env file: {DEFAULT_ENV_PATH} exists={DEFAULT_ENV_PATH.exists()}'); print(f'HOLYRICS_URL: {default_holyrics_url()}'); print(f'HOLYRICS_TOKEN present: {bool(env_setting(\"HOLYRICS_TOKEN\"))}')"

holyrics-probe:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/holyrics_client.py --probe

holyrics-test:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/live_runner.py --test-holyrics

replay-sample:
	env PYTHONPATH=packages/bible_parser_core/src \
	$(PYTHON) packages/bible_parser_core/tools/build_replay_case_sample.py

replay-audio:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/tools/replay_audio_cases.py

replay-audio-download:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/tools/replay_audio_cases.py --download

replay-compare:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/tools/compare_replay_reports.py

replay-holdout-clean:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/tools/replay_audio_cases.py \
		--cases $(HOLDOUT_CASES) \
		--download \
		--use-cluster-duration \
		--start $(HOLDOUT_REPLAY_START) \
		--limit $(HOLDOUT_REPLAY_LIMIT) \
		--ner-model $(NER_MODEL) \
		--output .cache/live_case_replay/replay_holdout_clean_v1.json

replay-holdout-old:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/tools/replay_audio_cases.py \
		--cases $(HOLDOUT_CASES) \
		--download \
		--use-cluster-duration \
		--start $(HOLDOUT_REPLAY_START) \
		--limit $(HOLDOUT_REPLAY_LIMIT) \
		--ner-model $(OLD_NER_MODEL) \
		--output .cache/live_case_replay/replay_holdout_old_baseline.json

replay-holdout-compare:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/tools/compare_replay_reports.py \
		--clean .cache/live_case_replay/replay_holdout_clean_v1.json \
		--old .cache/live_case_replay/replay_holdout_old_baseline.json \
		--output-json .cache/live_case_replay/replay_holdout_model_comparison.json \
		--output-md .cache/live_case_replay/replay_holdout_model_comparison.md

replay-holdout-analyze:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/tools/analyze_replay_errors.py \
		--report .cache/live_case_replay/replay_holdout_clean_v1.json \
		--output-json .cache/live_case_replay/replay_holdout_error_analysis.json \
		--output-md .cache/live_case_replay/replay_holdout_error_analysis.md

replay-holdout-analize: replay-holdout-analyze

replay-holdout-window-diagnose:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/tools/diagnose_replay_windows.py $(WINDOW_DIAG_ARGS)

replay-holdout-window-diagnose-case:
	env PYTHONPATH=$(PYTHONPATH) \
	$(PYTHON) apps/live_scripture_presenter/tools/diagnose_replay_windows.py \
		--start $(WINDOW_DIAG_START) \
		--limit 1 \
		--offsets=$(WINDOW_DIAG_OFFSETS) \
		--download \
		--download-full-audio \
		--apply-audio-offset \
		--keep-end-fixed \
		--rerun-diagnosed

holdout-candidates:
	env PYTHONPATH=packages/bible_parser_core/src \
	$(PYTHON) packages/bible_parser_core/tools/build_holdout_candidates.py $(HOLDOUT_CANDIDATES_ARGS)

holdout-review:
	env PYTHONPATH=packages/bible_parser_core/src \
	$(PYTHON) packages/bible_parser_core/tools/review_holdout_candidates.py $(HOLDOUT_REVIEW_ARGS)

holdout-review-edit:
	env PYTHONPATH=packages/bible_parser_core/src \
	$(PYTHON) packages/bible_parser_core/tools/review_holdout_candidates.py --edit-existing $(HOLDOUT_REVIEW_ARGS)

holdout-review-errors:
	env PYTHONPATH=packages/bible_parser_core/src \
	$(PYTHON) packages/bible_parser_core/tools/review_holdout_candidates.py --edit-existing --only-error-analysis $(HOLDOUT_REVIEW_ARGS)

holdout-iterate:
	@echo "Holdout iteration: start=$(HOLDOUT_ITERATE_START) limit=$(HOLDOUT_ITERATE_LIMIT)"
	$(MAKE) replay-holdout-clean HOLDOUT_REPLAY_START=$(HOLDOUT_ITERATE_START) HOLDOUT_REPLAY_LIMIT=$(HOLDOUT_ITERATE_LIMIT)
	$(MAKE) replay-holdout-analyze
	$(MAKE) holdout-review-errors HOLDOUT_REVIEW_ARGS="$(HOLDOUT_REVIEW_ARGS) $(HOLDOUT_ITERATE_REVIEW_ARGS)"
	@echo ""
	@echo "Iteration finished."
	@echo "Review report: .cache/live_case_replay/replay_holdout_error_analysis.md"
	@echo "Replay report: .cache/live_case_replay/replay_holdout_clean_v1.json"
	@echo "For the same batch after parser/resolver changes, run:"
	@echo "  make holdout-iterate HOLDOUT_ITERATE_START=$(HOLDOUT_ITERATE_START) HOLDOUT_ITERATE_LIMIT=$(HOLDOUT_ITERATE_LIMIT)"

replay-ner-suggestions:
	env PYTHONPATH=packages/bible_parser_core/src \
	$(PYTHON) packages/bible_parser_core/tools/build_replay_ner_suggestions.py \
		--output $(REPLAY_NER_SUGGESTIONS)

replay-ner-review:
	cd packages/bible_parser_core/tools && \
	env PYTHONPATH=../src \
	../../../$(PYTHON) review_ner_suggestions.py \
		--suggestions ../data/eval/spacy_train_replay_suggestions.json

sync-rodnik-dry-run:
	cd $(RODNIK_SYNC_DIR) && $(RODNIK_SYNC_PYTHON) $(RODNIK_SYNC_SCRIPT) --dry-run $(RODNIK_SYNC_ARGS)

sync-rodnik-transcripts:
	cd $(RODNIK_SYNC_DIR) && $(RODNIK_SYNC_PYTHON) $(RODNIK_SYNC_SCRIPT) $(RODNIK_SYNC_ARGS)

sync-rodnik-whisper-skipped-dry-run:
	cd $(RODNIK_SYNC_DIR) && $(RODNIK_SYNC_PYTHON) $(RODNIK_SYNC_SCRIPT) --dry-run $(RODNIK_WHISPER_SYNC_ARGS)

sync-rodnik-whisper-skipped:
	cd $(RODNIK_SYNC_DIR) && $(RODNIK_SYNC_PYTHON) $(RODNIK_SYNC_SCRIPT) $(RODNIK_WHISPER_SYNC_ARGS)

clean-training-data:
	env PYTHONPATH=packages/bible_parser_core/src \
	$(PYTHON) packages/bible_parser_core/tools/build_clean_training_data.py

ner-docbins:
	env PYTHONPATH=packages/bible_parser_core/src \
	$(PYTHON) packages/bible_parser_core/tools/prepare_spacy_docbins.py

train-ner-clean:
	env PYTHONPATH=packages/bible_parser_core/src \
	$(PYTHON) packages/bible_parser_core/tools/train_spacy_ner.py
