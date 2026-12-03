#!/bin/bash
# Separate environment for the LLM project (vLLM pins its own torch, so it is kept apart from env_portable).
set -e
module purge
module load Python/3.11.5-GCCcore-13.2.0
export PIP_CACHE_DIR=/mnt/scratch/kaflepra/pip-cache TMPDIR=/mnt/scratch/kaflepra/tmp
mkdir -p $TMPDIR
ENV=/mnt/scratch/kaflepra/portfolio/env_llm
[ -d $ENV ] || python -m venv $ENV
source $ENV/bin/activate
pip install -q --upgrade pip
pip install -q vllm
pip install -q sentence-transformers transformers datasets scikit-learn pandas pyarrow pyyaml matplotlib scipy rapidfuzz pytest
python -c "import vllm, torch, sentence_transformers, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'st', sentence_transformers.__version__, 'tf', transformers.__version__)"
echo ENV_DONE
