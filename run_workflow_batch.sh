#!/bin/bash
# Batch EFD -> LDA -> GUIDE workflow.
# The manifest contains one contour CSV path per line. All valid new samples
# are projected and classified in one R/GUIDE invocation.
set -e

MANIFEST="$1"
if [ -z "$MANIFEST" ] || [ ! -f "$MANIFEST" ]; then
  echo "Usage: $0 <contour_manifest.txt>"
  echo "The manifest must contain one existing contour CSV path per line."
  exit 1
fi

DATA_FILE="guide_input/combined_fd1_dmpa2r_data.txt"
GUIDE_IN="fold_1_guide_data_rf.in"
FEATURE_CSV="${FEATURE_CSV:-batch_efd_lda_features.csv}"
PREDICTIONS_JSON="${PREDICTIONS_JSON:-batch_predictions.json}"
BATCH_STATUS_TSV="${BATCH_STATUS_TSV:-batch_feature_status.tsv}"
export FEATURE_CSV PREDICTIONS_JSON BATCH_STATUS_TSV
rm -f "$FEATURE_CSV" "$PREDICTIONS_JSON" "$BATCH_STATUS_TSV"

echo "================================================================"
echo " Fly wing species classification workflow (BATCH unknown samples)"
echo "   manifest : $MANIFEST"
echo "   features : $FEATURE_CSV"
echo "================================================================"
echo "=== EFD -> normalisation -> matrix LDA -> combined GUIDE data ==="
Rscript process_features_batch.R "$MANIFEST" "$DATA_FILE" C.vicina Calliphoridae
echo "Feature export: $FEATURE_CSV"

# With no valid contours the R script writes per-file errors and no feature
# CSV. This is a completed batch with zero successes, not a GUIDE failure.
if [ ! -s "$FEATURE_CSV" ]; then
  echo "No valid samples; GUIDE was not run."
  exit 0
fi

echo
echo "=== One GUIDE random-forest run for all valid new samples ==="
rm -f guide_input/identification_prob.txt guide_input/guide_run.log
(cd guide_input && guide < "$GUIDE_IN" > guide_run.log 2>&1) || {
  echo "GUIDE failed. Log tail:"; tail -30 guide_input/guide_run.log; exit 1;
}
tail -12 guide_input/guide_run.log
echo

python3 parse_guide_batch.py \
  guide_input/identification_prob.txt \
  "$DATA_FILE" \
  "$FEATURE_CSV" \
  "$PREDICTIONS_JSON"
echo "Batch predictions: $PREDICTIONS_JSON"
