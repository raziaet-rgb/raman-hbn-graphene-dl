#!/usr/bin/env bash
# Full pipeline. With real data: put file_labels.csv in data/ and run build_dataset.py <raw-data-folder> first.
# Without real data: the first line creates a small synthetic dataset so the code can be tested.
set -e
cd "$(dirname "$0")"
QUICK=${QUICK:-}            # QUICK=--quick ./run_all.sh  -> 1 seed (and 5 epochs for the extra models)
[ -f data/X_low.npy ] || python3 scripts/make_synthetic_data.py
[ -f data/features_low.csv ] || python3 src/fit_features.py
mkdir -p results
for e in E2_low E3_low_withinmap E1_high_binary E1_high_3class; do
  python3 src/experiments.py $e $QUICK
done
for e in E2_low E3_low_withinmap E1_high_binary; do
  python3 src/more_models.py $e $QUICK
done
python3 src/analysis.py
