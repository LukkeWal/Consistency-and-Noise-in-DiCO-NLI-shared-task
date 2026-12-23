#!/bin/bash
# One-time setup on a Habrok login node. Run from the repository root: bash habrok/setup_env.sh
set -euo pipefail
module purge
module load Python/3.11.3-GCCcore-12.3.0        # `module avail Python` lists the versions
python -m venv "$HOME/venvs/dico"
source "$HOME/venvs/dico/bin/activate"
pip install --upgrade pip
pip install -r requirements.txt

# Official scorer from the task organizers (gitignored in our repo; Evaluator.py imports
# SemEval_source.evaluation_functions). Set ORGANIZER_REF to a commit to pin a version.
if [ ! -d SemEval_source ]; then
    git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git SemEval_source
    if [ -n "${ORGANIZER_REF:-}" ]; then git -C SemEval_source checkout "$ORGANIZER_REF"; fi
else
    echo "SemEval_source already exists; update it with: git -C SemEval_source pull"
fi

python PreProcessing.py                          # creates data/train.csv, val.csv, dev.csv

# Download the models once, so jobs can run offline and don't all hit Hugging Face at once.
export HF_HOME="/scratch/$USER/hf_cache"
python - <<'PY'
from transformers import AutoModelForSequenceClassification, AutoTokenizer
for name in ["microsoft/deberta-v3-base", "answerdotai/ModernBERT-base", "google-bert/bert-base-uncased",
             "Alibaba-NLP/gte-en-mlm-base"]:
    remote = name.startswith("Alibaba-NLP/")      # gte needs its custom model code cached as well
    revision = "5d8e84a2f6d9b819fd50fca613fae4f6ffcafa07" if remote else None  # see MODEL_REVISIONS
    AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=remote)
    AutoModelForSequenceClassification.from_pretrained(name, revision=revision, num_labels=4,
                                                       trust_remote_code=remote)
PY
mkdir -p logs/slurm runs
