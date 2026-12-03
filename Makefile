# Every step reads configs/experiments.yaml. GPU steps run on a cluster node (see hpcc/).
PY ?= python
export PYTHONPATH := src

data:      ; $(PY) scripts/01_prepare.py
baselines: ; $(PY) scripts/02_baselines.py
embedder:  ; $(PY) scripts/03_train_embedder.py
retrieve:  ; $(PY) scripts/04_retrieve.py
rerank:    ; $(PY) scripts/05_llm_rerank.py
agent:     ; $(PY) scripts/06_agent.py
judge:     ; $(PY) scripts/07_judge.py
summary:   ; $(PY) scripts/08_summarize.py
test:      ; $(PY) -m pytest -q tests

all: data baselines embedder retrieve rerank agent judge summary
.PHONY: data baselines embedder retrieve rerank agent judge summary test all
