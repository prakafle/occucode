set -e
python scripts/04_retrieve.py
python scripts/05_llm_rerank.py
python scripts/06_agent.py
python scripts/07_judge.py
python scripts/08_summarize.py
