# Official PTv3 Baseline Reproduction

Use this before any PTv3 + GGA run. The goal is to establish a trustworthy
S3DIS Area 5 PTv3 baseline first. The runner prefers the current official
`semseg-pt-v3m1-1-rpe.py` config and falls back to older PTv3 config names.

## Server Setup

Copy this directory to the server:

```bash
scp -P 30779 -r ptv3_baseline root@hn01-ssh.gpuhome.cc:/root/ptv3_baseline
```

Then on the server:

```bash
cd /root
bash /root/ptv3_baseline/install_pointcept_baseline.sh
bash /root/ptv3_baseline/run_ptv3_official_baseline.sh
```

The installer warns if the converted room count differs from `EXPECTED_ROOMS`
(default `272`). Override it only if you intentionally use a reduced processed
set:

```bash
EXPECTED_ROOMS=265 bash /root/ptv3_baseline/install_pointcept_baseline.sh
```

## Expected Gate

- If official PTv3 baseline is below 68 mIoU on Area 5, debug data conversion,
  split, labels, and evaluation first.
- If baseline reaches 70+ mIoU, freeze it as the comparison baseline and only
  then register/run GGA.

## Why This Exists

The GGA config changes more than one variable at once: it disables
FlashAttention, changes patch size, and adds geometry bias. This baseline path
keeps the official PTv3 recipe first so later GGA gains/losses are interpretable.
