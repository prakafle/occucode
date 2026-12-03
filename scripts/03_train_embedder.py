"""Fine-tune a sentence embedding model so a job title lands near its occupation's description.

Training pairs are (training title, occupation title plus description), with in-batch negatives
(multiple negatives ranking loss). The batch sampler keeps duplicate texts out of a batch, so two titles
from the same occupation never act as each other's negatives. Only training titles are used.
"""

from __future__ import annotations

import json

from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

from occucode.io import catalog, config
from occucode.io import train_titles as load_train
from occucode.onet import ROOT
from occucode.retrieval import QUERY_PREFIX

cfg = config()
ft = cfg["finetune"]
cat = catalog().set_index("code")
tr = load_train().explode("codes")
pairs = Dataset.from_dict({
    "anchor": [QUERY_PREFIX + t for t in tr.title],
    "positive": [cat.loc[c, "doc"] for c in tr.codes],
}).shuffle(seed=cfg["seed"])
print("pairs", len(pairs))

model = SentenceTransformer(ft["base_model"])
out = ROOT / cfg["embedders"]["finetuned"]
args = SentenceTransformerTrainingArguments(
    output_dir=str(out) + "_ckpt", num_train_epochs=ft["epochs"], per_device_train_batch_size=ft["batch_size"],
    learning_rate=ft["lr"], warmup_steps=ft["warmup_steps"], bf16=True, batch_sampler=BatchSamplers.NO_DUPLICATES,
    logging_steps=50, save_strategy="no", seed=cfg["seed"], report_to=[],
)
trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=pairs,
                                     loss=MultipleNegativesRankingLoss(model))
trainer.train()
model.save(str(out))
(ROOT / "results" / "embedder_train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
print("saved", out)
