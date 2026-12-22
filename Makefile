.PHONY: setup demo eval gate test

setup:
	python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && pip install faster-whisper pytest

demo:
	. .venv/bin/activate && python scripts/run_demo.py --audio eval/audio/conversation1.wav --out out/result.json --asr-model tiny

eval:
	. .venv/bin/activate && python scripts/run_eval.py --manifest eval/manifest.jsonl --out out/eval.json --asr-model tiny

gate:
	. .venv/bin/activate && python scripts/run_eval.py --manifest eval/manifest.jsonl --baseline out/baseline.json --out out/eval.json --max-wer-regression 0.03 --max-rtf 1.0 --asr-model tiny

test:
	. .venv/bin/activate && pytest -q
