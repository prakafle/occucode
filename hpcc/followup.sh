set -e
python -m pytest -q tests
python scripts/04_retrieve.py
python scripts/05_llm_rerank.py --variant=examples
python scripts/08_summarize.py
