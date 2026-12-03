module purge
module load Python/3.11.5-GCCcore-13.2.0
source /mnt/scratch/kaflepra/portfolio/env_llm/bin/activate
export PYTHONUNBUFFERED=1 PYTHONPATH=src HF_HOME=/mnt/scratch/kaflepra/hf_cache TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
cd /mnt/scratch/kaflepra/portfolio/occucode
export VLLM_CACHE_ROOT=/mnt/scratch/kaflepra/vllm_cache
