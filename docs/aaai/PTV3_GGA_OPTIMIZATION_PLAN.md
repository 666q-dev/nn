# PTv3 + GGA AAAI Optimization Plan

Date: 2026-07-09
Target: S3DIS Area 5 semantic segmentation with one RTX 4090.

## Current Diagnosis

The current single-GPU scratch run is not a publishable baseline by itself. The
clean epoch-22 evaluation was 49.37 mIoU, while the downloaded official PTv3
checkpoint reports `best_metric_value = 0.719192785145279`. The gap is too large
to solve by only continuing the same training recipe.

The main bottleneck is not only model design. It is the experimental protocol:
official PTv3 expects a reliable Pointcept data format, true normals, stable
Area-5 evaluation, and a checkpoint-initialized fine-tuning path. The GGA branch
must be added as a small, measurable adapter instead of replacing the full PTv3
training path.

## Optimization Table

| Priority | Action | Local change | Expected effect | Cost on 1x4090 | Risk | Verification |
|---|---|---|---:|---|---|---|
| P0 | Calibrate official checkpoint | Keep official PTv3 config and evaluate `model_best.pth` first | Establish true ceiling and data correctness | Eval only | Low | Area 5 mIoU within a few points of official 71.92/73.6 |
| P0 | Recompute real normals | Add normal cache script for every Pointcept S3DIS room | Fix PTv3 input quality and make GGA credible | Offline CPU preprocessing | Medium | `normal.npy` exists, finite, nonzero mean norm near 1 |
| P1 | Zero-init GGA adapter | Register `PT-v3m1-GGA` and inject geometry bias with zero-initialized output | Starts exactly from official behavior, then learns geometry | Low to medium | Low | Official weights load with only GGA keys missing |
| P1 | Freeze-first fine-tuning | Train GGA/seg head first, then unfreeze last decoder/encoder stage | Avoid destroying pretrained PTv3 | Low | Medium | Early val mIoU should not collapse below calibrated baseline |
| P1 | Standardize eval | One config, Area 5, grid 0.02, full 68 rooms, no cache reuse | Makes claims defensible | Eval only | Low | Logs list all rooms and final mIoU/mAcc/allAcc |
| P2 | GGA ablations | full, no curvature, no alpha, no GGA, k=8/16/32 | Publishable contribution evidence | Several short runs | Medium | Table with identical seed/protocol |
| P2 | Class-balanced loss tuning | Keep CE+Lovasz, optionally add class reweight only after baseline is stable | Helps rare classes | Low | Medium | Per-class IoU improves without allAcc collapse |
| P3 | Distillation from official logits | Use official checkpoint as teacher for GGA fine-tune | Stabilizes adapter learning | Extra eval cache | Medium | Student mIoU improves over adapter-only |

## Research Position

The defensible paper story is:

> Geometry-guided, parameter-efficient adaptation of serialized point
> transformers for resource-constrained indoor point cloud segmentation.

This fits the current resource constraint better than claiming a full new SOTA
backbone. PTv3 provides the serialized attention baseline; GGA contributes a
local surface-aware bias using normals and curvature; the zero-init adapter and
freeze-first schedule make it practical on one 4090.

Relevant anchors:

- Point Transformer V3, CVPR 2024 Oral: serialized point patches and efficient
  attention. https://arxiv.org/abs/2312.10035
- Point Prompt Training: multi-dataset point cloud pretraining improves PTv3.
  https://arxiv.org/abs/2308.09718
- PointNeXt: training strategy and scaling can matter more than architecture.
  https://arxiv.org/abs/2206.04670
- Pointcept official code/model zoo baseline. https://github.com/Pointcept/Pointcept

## Reasonableness Checklist

| Check | Pass condition | Status |
|---|---|---|
| Fair baseline | Official PTv3 runs unchanged before GGA | Required before claims |
| One-variable ablation | Every GGA table changes one switch only | Planned |
| Resource fit | Batch size 1-2, patch 128, AMP on, eval separate | Planned |
| Weight compatibility | Official checkpoint loads with strict=False; original keys unchanged | Implemented by adapter design |
| Data validity | `normal.npy` is real geometry, not zeros | Script added |
| Publishable evidence | Full eval, per-class IoU, ablations, compute cost | Planned |
| Failure guard | If official checkpoint eval < 68, debug data before training | Required |

## Immediate Run Order

1. Prepare Pointcept-format S3DIS with real `coord.npy`, `color.npy`,
   `normal.npy`, and `segment.npy`.
2. Run official PTv3 checkpoint evaluation with `semseg-pt-v3m1-1-rpe.py`.
3. Run `PT-v3m1-GGA` with official weights and zero-init GGA.
4. First fine-tune only GGA-related parameters and segmentation head.
5. If validation is stable, unfreeze the last PTv3 stage.
6. Produce ablation table and per-class error analysis.

