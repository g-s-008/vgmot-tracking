### Main metrics (MOT17-val_half)

| Experiment | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Re-ID after occlusion |
|---|---|---|---|---|---|---|---|
| e0_iou_only | 48.0 | 54.4 | 42.7 | 56.0 | 45.7 | 251 | 0.404 (57/141) |
| e0_iou_only_oracle | 96.3 | 94.7 | 97.9 | 96.9 | 99.5 | 51 | 0.987 (155/157) |
| e10_ours_full_swin | 46.4 | 50.8 | 42.7 | 53.5 | 45.7 | 303 | 0.453 (68/150) |
| e11_weighted_swin | 45.4 | 49.6 | 42.1 | 51.9 | 45.2 | 307 | 0.447 (68/152) |
| e1_botsort_swin_s_in | 48.5 | 55.5 | 42.8 | 56.8 | 45.7 | 264 | 0.408 (58/142) |
| e2_botsort_resnet50_in | 48.7 | 56.0 | 42.8 | 57.2 | 45.7 | 260 | 0.433 (61/141) |
| e3_botsort_dinov2 | 48.2 | 54.9 | 42.8 | 56.4 | 45.7 | 259 | 0.404 (57/141) |
| e4_botsort_osnet | 48.9 | 56.5 | 42.7 | 57.5 | 45.7 | 261 | 0.418 (59/141) |
| e4_botsort_osnet_oracle | 95.9 | 94.0 | 97.9 | 96.8 | 99.5 | 52 | 0.962 (151/157) |
| e5_weighted_osnet | 46.4 | 51.9 | 41.9 | 52.9 | 43.9 | 331 | 0.457 (75/164) |
| e5_weighted_osnet_oracle | 92.7 | 88.3 | 97.4 | 92.0 | 99.2 | 46 | 0.968 (152/157) |
| e6_visgate_cost_osnet | 46.5 | 51.5 | 42.3 | 53.5 | 45.3 | 309 | 0.427 (67/157) |
| e7_visgate_update_osnet | 47.0 | 53.5 | 41.6 | 54.3 | 44.0 | 331 | 0.491 (79/161) |
| e8_conf_update_osnet | 46.8 | 52.8 | 41.8 | 54.5 | 44.5 | 326 | 0.554 (93/168) |
| e9_ours_full_osnet | 46.4 | 51.7 | 42.0 | 53.7 | 44.8 | 295 | 0.428 (68/159) |
| e9_ours_full_osnet_oracle | 94.4 | 91.5 | 97.5 | 94.7 | 99.3 | 55 | 0.981 (155/158) |

### ID switches per 1k matched boxes, by GT visibility (MOT17-val_half)

| Experiment | [0.00,0.25] | [0.25,0.50] | [0.50,0.75] | [0.75,1.00] |
|---|---|---|---|---|
| e0_iou_only | 47.09 | 21.42 | 11.64 | 4.16 |
| e0_iou_only_oracle | 0.65 | 0.21 | 1.59 | 1.43 |
| e10_ours_full_swin | 54.01 | 25.48 | 14.82 | 5.33 |
| e11_weighted_swin | 56.49 | 29.62 | 10.98 | 5.75 |
| e1_botsort_swin_s_in | 45.19 | 22.33 | 11.43 | 4.96 |
| e2_botsort_resnet50_in | 45.88 | 24.05 | 11.19 | 4.76 |
| e3_botsort_dinov2 | 45.26 | 22.31 | 10.95 | 4.61 |
| e4_botsort_osnet | 48.06 | 24.03 | 11.43 | 4.41 |
| e4_botsort_osnet_oracle | 3.13 | 0.42 | 2.08 | 1.25 |
| e5_weighted_osnet | 74.04 | 33.36 | 12.15 | 4.78 |
| e5_weighted_osnet_oracle | 1.38 | 1.37 | 0.61 | 0.85 |
| e6_visgate_cost_osnet | 59.08 | 28.06 | 14.09 | 5.01 |
| e7_visgate_update_osnet | 74.98 | 30.97 | 11.62 | 5.76 |
| e8_conf_update_osnet | 63.13 | 36.36 | 11.36 | 5.68 |
| e9_ours_full_osnet | 56.01 | 29.26 | 10.47 | 4.94 |
| e9_ours_full_osnet_oracle | 1.09 | 0.84 | 2.20 | 1.39 |
