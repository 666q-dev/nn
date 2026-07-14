_base_ = ["./semseg-pt-v3m1-1-rpe.py"]

# Load the official PTv3 S3DIS checkpoint first. The new GGA keys are missing
# by design and are zero-initialized, so the model starts from official behavior.
weight = "pretrained/ptv3_s3dis_official/model_best.pth"
resume = False

# One RTX 4090 friendly defaults.
batch_size = 1
num_worker = 4
enable_amp = True
empty_cache = True

model = dict(
    backbone=dict(
        type="PT-v3m1-GGA",
        enable_flash=False,
        upcast_attention=True,
        upcast_softmax=True,
        gga_hidden_channels=32,
        gga_normal_k=16,
        gga_use_curvature=True,
        gga_use_adaptive_alpha=True,
        gga_use_abs_normal=True,
        gga_init_zero=True,
    )
)

# Use a conservative fine-tuning LR. The official 0.006 scratch recipe was
# unstable with batch_size=1 in the previous run.
epoch = 300
eval_epoch = 10
optimizer = dict(type="AdamW", lr=0.0005, weight_decay=0.05)
scheduler = dict(
    type="OneCycleLR",
    max_lr=[0.0005, 0.00005],
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)
param_dicts = [
    dict(keyword="gga", lr=0.0005),
    dict(keyword="block", lr=0.00005),
]

save_path = "exp/s3dis/semseg-pt-v3m1-1-rpe-gga-adapter"
