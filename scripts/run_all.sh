#!/usr/bin/env bash
# Full pipeline for one dataset. Expect ~1-2 GPU hours on a Colab T4 for MOT17 val_half
# (detection + embeddings dominate; every tracker run afterwards takes seconds on CPU).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-MOT17}
ROOT=${ROOT:-data/$DATA}
OSNET=${OSNET:-weights/osnet_x1_0_msmt17.pth}
OV="dataset.name=$DATA dataset.root=$ROOT"

# 1) detections: YOLO and oracle (ground truth)
python scripts/cache_detections.py --config configs/base.yaml $OV
python scripts/cache_detections.py --config configs/base.yaml $OV detections.source=oracle detections.tag=oracle

# 2) embeddings for both detection sets
for TAG in yolo11x oracle; do
  for ENC in swin_s_imagenet resnet50_imagenet dinov2_vits14; do
    python scripts/cache_embeddings.py --config configs/base.yaml --encoder $ENC $OV detections.tag=$TAG
  done
  python scripts/cache_embeddings.py --config configs/base.yaml --encoder osnet_x1_0 --weights "$OSNET" $OV detections.tag=$TAG
done

# 3) tune the gate on train_half (needs train_half caches too)
# python scripts/sweep.py --config configs/experiments/e9_ours_full_osnet.yaml

# 4) all experiments with YOLO detections, then the key ones with oracle detections
for CFG in configs/experiments/*.yaml; do
  python scripts/run_tracker.py --config "$CFG" $OV
done
for E in e0_iou_only e4_botsort_osnet e5_weighted_osnet e9_ours_full_osnet; do
  python scripts/run_tracker.py --config configs/experiments/$E.yaml $OV detections.tag=oracle name=${E}_oracle
done

# 5) score + tables + figure
python scripts/evaluate.py --configs configs/experiments/*.yaml -- $OV
for E in e0_iou_only e4_botsort_osnet e5_weighted_osnet e9_ours_full_osnet; do
  python scripts/evaluate.py --configs configs/experiments/$E.yaml -- $OV detections.tag=oracle name=${E}_oracle
done
python scripts/make_tables.py --bench "$DATA-val_half" | tee "results/tables_$DATA.md"
python scripts/plot_occlusion.py --bench "$DATA-val_half" --names e0_iou_only e5_weighted_osnet e9_ours_full_osnet \
  --out "results/figures/idsw_by_visibility_$DATA.png"
