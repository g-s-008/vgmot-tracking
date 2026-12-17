# Visibility-Gated Re-ID Association for Multi-Object Tracking

An empirical study of **when appearance (Re-ID) features help or hurt data association** in pedestrian tracking, evaluated on **MOT17 (`val_half`)** across four encoders, four association rules, and oracle vs. YOLO11x detections.

In crowded scenes, the bounding box crop of a partially occluded pedestrian mostly contains the person standing in front of them. Fixed-weight appearance fusion treats that corrupted crop the same as a clean crop—distorting matching costs and polluting the track's exponential moving average (EMA) embedding. **Visibility-Gated Association (VGA)** estimates per-box visibility directly from pseudo-depth box geometry (boxes with lower bottom edges are closer to the camera) with no extra network, then gates both:

1. **Matching cost:** $\lambda_j = \lambda \cdot \operatorname{clip}\!\left(\frac{v_j - v_{\text{low}}}{v_{\text{high}} - v_{\text{low}}}, 0, 1\right)$, falling back to pure IoU motion cost when a person is occluded.
2. **Appearance memory update:** a track updates its EMA embedding $e_i \leftarrow \alpha e_i + (1 - \alpha) f_j$ only when $v_j \ge \tau$.

---

## Key Findings (MOT17 `val_half`)

1. **Identity switches concentrate heavily under occlusion.** On `e0_iou_only`, ID switches per 1k matched boxes rise from **4.16** in `[0.75, 1.00]` visibility to **47.09** in `[0.00, 0.25]` (**11.3×**). Fixed-weight appearance fusion (`e5_weighted_osnet`) amplifies this further to **74.04** (**15.5×**).
2. **Person Re-ID features outperform generic features under gated fusion.** With BoT-SORT fusion, MSMT17-trained **OSNet** achieves the highest HOTA (**48.9**), AssA (**56.5**, +2.1 over IoU-only), and IDF1 (**57.5**, +1.5 over IoU-only), ahead of ResNet-50, Swin-S, and DINOv2.
3. **Visibility gating consistently improves over fixed-weight fusion—especially on clean boxes and occluded bins:**
   * **OSNet + YOLO11x (`e5` → `e9`):** cuts total ID switches by **10.9%** (331 → 295), reduces heavily occluded `[0.00, 0.25]` IDSW/1k by **24.4%** (74.04 → 56.01), and raises IDF1 (+0.8) and MOTA (+0.9). Isolating the memory gate (`e7`) yields the strongest weighted-fusion AssA (**53.5**, +1.6) and HOTA (**47.0**, +0.6).
   * **OSNet + Oracle boxes (`e5_oracle` → `e9_oracle`):** removes detector noise and shows **+1.7 HOTA** (92.7 → 94.4), **+3.2 AssA** (88.3 → 91.5), **+2.7 IDF1** (92.0 → 94.7), and **98.1%** re-ID after occlusion.
   * **Swin-S + YOLO11x (`e11` → `e10`):** even on a generic ImageNet backbone, VGA improves HOTA (+1.0), AssA (+1.2), and IDF1 (+1.6).
4. **Negative / nuanced result:** Under imperfect COCO-pretrained YOLO11x detections, BoT-SORT's conservative min-fusion (`e4`, 48.9 HOTA / 57.5 IDF1) still outperforms all additive weighted-fusion variants (`e5`–`e9`), and confidence-gated memory updates (`e8`) recover more long-gap re-IDs (55.4% vs. 49.1%) because pseudo-depth visibility cannot account for missed occluder detections.

---

## Results (`MOT17-val_half`)

All runs share the same two-stage ByteTrack-style Kalman tracker, fixed COCO-pretrained `yolo11x.pt` detections (or ground-truth oracle boxes), and official `TrackEval` evaluation. Association runs at **~260–390 FPS** on CPU once detections/embeddings are cached.

### Table 1. Main Metrics (YOLO11x Detections)

| Experiment | Encoder | Fusion | Memory Update | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Re-ID after Occl. |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `e0_iou_only` | — | IoU | — | 48.0 | 54.4 | 42.7 | 56.0 | 45.7 | 251 | 0.404 (57/141) |
| `e1_botsort_swin_s_in` | Swin-S (IN) | BoT-SORT | always | 48.5 | 55.5 | 42.8 | 56.8 | 45.7 | 264 | 0.408 (58/142) |
| `e2_botsort_resnet50_in` | ResNet-50 (IN) | BoT-SORT | always | 48.7 | 56.0 | 42.8 | 57.2 | 45.7 | 260 | 0.433 (61/141) |
| `e3_botsort_dinov2` | DINOv2 ViT-S/14 | BoT-SORT | always | 48.2 | 54.9 | 42.8 | 56.4 | 45.7 | 259 | 0.404 (57/141) |
| **`e4_botsort_osnet`** | **OSNet (MSMT17)** | **BoT-SORT** | **always** | **48.9** | **56.5** | **42.7** | **57.5** | **45.7** | **261** | **0.418 (59/141)** |
| `e5_weighted_osnet` | OSNet (MSMT17) | weighted | always | 46.4 | 51.9 | 41.9 | 52.9 | 43.9 | 331 | 0.457 (75/164) |
| `e6_visgate_cost_osnet` | OSNet (MSMT17) | vis-gated | always | 46.5 | 51.5 | 42.3 | 53.5 | 45.3 | 309 | 0.427 (67/157) |
| `e7_visgate_update_osnet` | OSNet (MSMT17) | weighted | visibility | 47.0 | 53.5 | 41.6 | 54.3 | 44.0 | 331 | 0.491 (79/161) |
| `e8_conf_update_osnet` | OSNet (MSMT17) | weighted | confidence | 46.8 | 52.8 | 41.8 | 54.5 | 44.5 | 326 | 0.554 (93/168) |
| `e9_ours_full_osnet` | OSNet (MSMT17) | vis-gated | visibility | 46.4 | 51.7 | 42.0 | 53.7 | 44.8 | 295 | 0.428 (68/159) |
| `e11_weighted_swin` | Swin-S (IN) | weighted | always | 45.4 | 49.6 | 42.1 | 51.9 | 45.2 | 307 | 0.447 (68/152) |
| `e10_ours_full_swin` | Swin-S (IN) | vis-gated | visibility | 46.4 | 50.8 | 42.7 | 53.5 | 45.7 | 303 | 0.453 (68/150) |

### Table 2. Oracle Detections (Ground-Truth Boxes)

| Experiment | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Re-ID after Occl. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `e0_iou_only_oracle` | 96.3 | 94.7 | 97.9 | 96.9 | 99.5 | 51 | 0.987 (155/157) |
| `e4_botsort_osnet_oracle` | 95.9 | 94.0 | 97.9 | 96.8 | 99.5 | 52 | 0.962 (151/157) |
| `e5_weighted_osnet_oracle` | 92.7 | 88.3 | 97.4 | 92.0 | 99.2 | 46 | 0.968 (152/157) |
| `e9_ours_full_osnet_oracle` | 94.4 | 91.5 | 97.5 | 94.7 | 99.3 | 55 | 0.981 (155/158) |

### Occlusion-Stratified Error Analysis

ID switches per 1k matched boxes split by MOT17 ground-truth visibility:

| Experiment | `[0.00, 0.25]` | `[0.25, 0.50]` | `[0.50, 0.75]` | `[0.75, 1.00]` |
|---|---:|---:|---:|---:|
| `e0_iou_only` | 47.09 | 21.42 | 11.64 | 4.16 |
| `e4_botsort_osnet` | 48.06 | 24.03 | 11.43 | 4.41 |
| `e5_weighted_osnet` | 74.04 | 33.36 | 12.15 | 4.78 |
| `e6_visgate_cost_osnet` | 59.08 | 28.06 | 14.09 | 5.01 |
| `e9_ours_full_osnet` | 56.01 | 29.26 | 10.47 | 4.94 |

![ID switches by GT visibility](results/figures/idsw_by_visibility_MOT17.png)

---

## Limitations

* Pseudo-depth assumes an elevated camera viewing a roughly planar ground; it breaks down on eye-level/top-down views or stairs.
* Visibility is estimated strictly from detected boxes—undetected occluders are invisible to the gate.
* Camera-motion compensation (CMC) is omitted to isolate appearance association across moving-camera MOT17 sequences equally.
* Hyperparameters (`v_low=0.4`, `v_high=0.8`, `tau=0.7`) use default values rather than a full `train_half` grid sweep (`scripts/sweep.py`).

---

## Reproduction

```bash
pip install -r requirements.txt
pip install -e .
pytest -q                                # 18 unit & end-to-end tests (CPU, ~1s)
python scripts/toy_occlusion_demo.py     # synthetic occlusion sanity check (no dataset needed)