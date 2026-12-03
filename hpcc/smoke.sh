set -e
python scripts/03_train_embedder.py
SMOKE=1 python scripts/04_retrieve.py
SMOKE=1 python scripts/05_llm_rerank.py qwen3-1.7b
SMOKE=1 python scripts/06_agent.py qwen3-1.7b
