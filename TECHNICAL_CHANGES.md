# 技术修改文档

> 本文档完整记录项目「基于人型机器人的室内场景点云分割」的全部代码改动，
> 包括路线 A（自研模型 GPU 化）、路线 B（PointNeXt + GGA）、路线 C（PTv3 + GGA）三套方案。
> 每一节标注：使用了什么技术、改动了哪个文件、改了什么、为什么改、如何回退或调参。

---

## 0. 项目技术栈总览

| 层 | 技术 | 版本/说明 |
|----|------|-----------|
| 深度学习框架 | PyTorch | 2.7.1 (本地) / 2.11.0+cu128 (服务器) |
| CUDA | CUDA Toolkit | 11.8 (本地) / 12.8 (服务器) |
| GPU | NVIDIA RTX 4090 | 24GB VRAM, 服务器租用 |
| 数据集 | S3DIS | 6 Area, 272 房间, 13 类, N×7 npy 格式 |
| 底座模型-路线A | 自研 PointTransformerV3 | 局部 k-NN 自注意力 + 混合位置编码 |
| 底座模型-路线B | PointNeXt-S (NeurIPS'22) | OpenPoints 框架, 层次化 Set Abstraction |
| 底座模型-路线C | Point Transformer V3 (CVPR'24 Oral) | Pointcept 框架, 序列化注意力 + FlashAttention |
| 创新模块 | GGA (Geometry-Guided Attention) | 法向+曲率引导的几何注意力偏置 |
| 仿真平台 | Webots | 机器人室内感知(毕设应用层) |
| 评测指标 | mIoU (mean IoU) | S3DIS Area 5 单 split |

---

## 1. 路线 A：自研模型 GPU 化

### 1.1 目标

将自研 PointTransformerV3 从 CPU 小配置（10.5% mIoU）升级到 GPU 大配置，预期 35-45% mIoU。

### 1.2 改动文件清单

| 文件 | 改动类型 | 技术要点 |
|------|---------|---------|
| `train/config.py` | 修改 | 显存自适应三档配置 |
| `data/data_utils.py` | 修改 | 4 种数据增强 |
| `train/train.py` | 修改 | AMP 混合精度训练 |
| `models/PointTransformV3.py` | 修改 | 分块 k-NN 修复 OOM |
| `train/eval.py` | 修改 | 修复 3 个致命 bug |
| `run_4090.sh` | 新建 | 服务器一键训练脚本 |
| `SERVER_DEPLOY.md` | 新建 | 部署检查清单 |

---

### 1.3 `train/config.py` — 显存自适应配置

**技术**: 基于 GPU 显存自动选择配置档（large/medium/small），避免手动调参导致 OOM。

**改动位置**: 文件开头替换硬编码参数为三档自适应

```python
# 核心改动：检测 GPU 显存，自动选配置
_GPU_VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

if _GPU_VRAM_GB >= 20:        # 4090 24G → large
    _PROFILE = 'large'
elif _GPU_VRAM_GB >= 7:       # 4060 8G → medium
    _PROFILE = 'medium'
else:                         # CPU → small
    _PROFILE = 'small'

_PROFILES = {
    'large':  dict(num_points=8192, d_model=128, n_heads=8, n_layers=6, batch_size=8, ...),
    'medium': dict(num_points=4096, d_model=96,  n_heads=6, n_layers=4, batch_size=8, ...),
    'small':  dict(num_points=2048, d_model=64,  n_heads=4, n_layers=2, batch_size=4, ...),
}
```

**三档配置对比**:

| 参数 | small (CPU) | medium (8G GPU) | large (4090 24G) |
|------|------------|----------------|-----------------|
| NUM_POINTS | 2048 | 4096 | 8192 |
| D_MODEL | 64 | 96 | 128 |
| N_HEADS | 4 | 6 | 8 |
| N_LAYERS | 2 | 4 | 6 |
| BATCH_SIZE | 4 | 8 | 8 |
| EPOCHS | 100 | 150 | 200 |
| LR | 5e-4 | 8e-4 | 1e-3 |

**如何调参**: 修改 `_PROFILES` 字典中对应档位的数值。例如 4090 显存有富余想加大 batch：
```python
'large': dict(..., batch_size=12, ...)
```

**如何回退**: 删除 `_PROFILES` 和 `_PROFILE` 相关代码，恢复原来的硬编码值。

---

### 1.4 `data/data_utils.py` — 数据增强

**技术**: PointNeXt 论文核心发现——数据增强比改架构更重要。加入 4 种几何+颜色增强。

**改动位置 1**: 文件顶部新增 4 个增强函数

```python
def random_rotate_z(xyz):
    """绕 Z 轴随机旋转 ±180°（室内场景重力轴朝 Z）"""
    theta = np.random.uniform(-np.pi, np.pi)
    R = [[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]
    return xyz @ R.T

def random_scale(xyz, lo=0.8, hi=1.2):
    """随机缩放 0.8~1.2x"""
    return xyz * uniform(lo, hi)

def random_jitter(xyz, sigma=0.01, clip=0.05):
    """高斯抖动，每个点独立加噪"""
    return xyz + clamp(randn * sigma, -clip, clip)

def random_rgb_jitter(rgb, sigma=0.1, clip=0.2):
    """RGB 颜色抖动"""
    return clamp(rgb + randn * sigma, 0, 1)
```

**改动位置 2**: `S3DISDataset.__init__` 新增 `augment` 参数

```python
def __init__(self, ..., augment=None):
    # 仅 train split 默认开启增强
    self.augment = augment if augment is not None else (split == 'train')
```

**改动位置 3**: `__getitem__` 中采样后、归一化前插入增强

```python
if self.augment:
    xyz_only = random_rotate_z(xyz_only)      # 旋转
    xyz_only = random_scale(xyz_only)         # 缩放
    xyz_only = random_jitter(xyz_only)        # 抖动
    rgb_tensor = random_rgb_jitter(rgb_tensor) # 颜色抖动
```

**如何调参**: 
- 关闭增强: `augment=False`
- 调抖动强度: 改 `sigma` 和 `clip`
- 加旋转增强（绕 X/Y 轴）: 在 `random_rotate_z` 旁加 `random_rotate_x/y`

---

### 1.5 `train/train.py` — AMP 混合精度

**技术**: PyTorch Automatic Mixed Precision (AMP)，4090 上训练速度 ×2，显存减半。

**改动位置 1**: `train_one_epoch` 函数中替换前向+反向

```python
# 旧: 纯 fp32
outputs = model(xyz)
loss.backward()
optimizer.step()

# 新: AMP autocast + GradScaler
use_amp = USE_MIXED_PRECISION and torch.cuda.is_available()
scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

with torch.amp.autocast(device_type='cuda', enabled=use_amp):
    outputs = model(xyz)
    loss = criterion(outputs, labels)

if use_amp:
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
    scaler.step(optimizer)
    scaler.update()
else:
    loss.backward()
    optimizer.step()
```

**改动位置 2**: `train_model` 中修复 `.half()` 调用

```python
# 旧: model.half() — LayerNorm 也变 fp16，数值不稳定
# 新: model.to_half() — 模型自带方法，保持 LayerNorm 为 fp32
if LOW_GPU_MEMORY and torch.cuda.is_available():
    model = model.to_half()
```

**如何调参**: 
- 关闭 AMP: `USE_MIXED_PRECISION = False`（在 config.py）
- 调梯度裁剪: 改 `GRADIENT_CLIP` 值

---

### 1.6 `models/PointTransformV3.py` — 分块 k-NN 修复 OOM

**技术**: 分块 k-NN (chunked k-NN) 替代 `torch.cdist` 的 N×N 全距离矩阵，避免大点数 OOM。

**问题**: 原代码 `torch.cdist(xyz, xyz)` 生成 (B, N, N) 矩阵，N=8192+B=16 时占 4GB/层 × 6 层 = 24GB → 4090 也 OOM。同时 `gather` 的 backward 对 `expand` 视图 materialize 导致额外 24GB。

**改动位置 1**: 新增 `knn_chunked` 函数（文件顶部）

```python
def knn_chunked(xyz, k, chunk_size=2048):
    """分块 k-NN：峰值显存从 B×N×N 降至 B×chunk×N"""
    B, N, _ = xyz.shape
    if N <= chunk_size:
        dist = torch.cdist(xyz, xyz)
        _, idx = torch.topk(dist, k=k, dim=-1, largest=False)
        return idx
    idx_parts = []
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        chunk = xyz[:, start:end, :]
        dist = torch.cdist(chunk, xyz)  # (B, chunk, N) 而非 (B, N, N)
        _, idx = torch.topk(dist, k=k, dim=-1, largest=False)
        idx_parts.append(idx)
    return torch.cat(idx_parts, dim=1)
```

**改动位置 2**: `forward` 中替换距离计算

```python
# 旧: dist = torch.cdist(xyz, xyz)  # (B, N, N) → OOM
# 新: idx_k = knn_chunked(xyz, self.num_neighbors)  # 分块，峰值 B×2048×N
```

**改动位置 3**: `forward` 中修复 gather 的 expand 方向

```python
# 旧: k.unsqueeze(2).expand(-1, -1, N, -1, -1)  # expand N 倍 → backward materialize 24GB
#     torch.gather(..., dim=3, index=idx_k)      # gather 沿 dim=3（N 维）

# 新: k.unsqueeze(3).expand(-1, -1, -1, K, -1)  # expand K 倍（K=32）→ 仅 384MB
#     torch.gather(..., dim=2, index=idx_k_exp)  # gather 沿 dim=2（K 维）
```

**显存对比**:

| 配置 | 旧代码峰值 | 新代码峰值 |
|------|----------|----------|
| N=4096, B=8 | OOM (24GB+) | 3.18 GB ✅ |
| N=8192, B=1 | 1.46 GB | ~1 GB ✅ |
| N=8192, B=8 (4090) | OOM | ~12 GB ✅ |

**如何调参**: 
- 调 chunk_size: `knn_chunked(xyz, k, chunk_size=1024)` 更省显存但更慢
- 调 k 值: 修改 `num_neighbors` 参数（默认 32）

---

### 1.7 `train/eval.py` — 修复 3 个致命 bug

**Bug 1**: `S3DISDataset` 参数名错误

```python
# 旧: root=DATA_ROOT, num_points=NUM_POINTS  → TypeError
# 新: data_root=DATA_ROOT, n_points=NUM_POINTS  → 正确
```

**Bug 2**: `torch.max` 取错维度

```python
# 旧: _, preds = torch.max(outputs, dim=1)  # dim=1 是点维度 → (B, C) 而非 (B, N)
# 新: _, preds = torch.max(outputs, dim=2)  # dim=2 是类别维度 → (B, N) ✅
```

**Bug 3**: 模型架构硬编码

```python
# 旧: model = PointTransformerV3(input_dim=3, d_model=64, n_heads=4, n_layers=2)
# 新: 从 config 读取 INPUT_DIM, D_MODEL, N_HEADS, N_LAYERS
#     model = PointTransformerV3(input_dim=INPUT_DIM, d_model=D_MODEL, ...)
```

**Bug 4**: 去噪器 input_dim 不匹配

```python
# 旧: denoiser = PointCloudDenoiser(input_dim=INPUT_DIM)  # =6 但传入 3 维
# 新: denoiser = PointCloudDenoiser(input_dim=3)  # 固定 3，去噪器只处理 xyz
```

---

## 2. 路线 B：PointNeXt-S + GGA

### 2.1 目标

在 PointNeXt-S 底座上插入 GGA（几何引导注意力）模块，预期 70-73% mIoU。

### 2.2 技术架构

```
PointNeXt-S (NeurIPS'22, 0.79M params)
  ├── SetAbstraction (FPS + ball query + max pool)  ← 不改
  ├── InvResMLP × 5 stages                          ← 替换其中 LocalAggregation
  │     └── LocalAggregation (MLP + maxpool)        ← 替换为 GGA
  │           └── GGA: 法向+曲率+自适应α注意力       ← 创新点
  └── FeaturePropogation (上采样 + skip connection)  ← 不改
```

### 2.3 新增文件

| 文件 | 路径 | 技术说明 |
|------|------|---------|
| `gga.py` | `openpoints/models/layers/gga.py` | GGA 模块核心实现 |
| `pointnext_gga.py` | `openpoints/models/backbone/pointnext_gga.py` | GGA 版 PointNextEncoder |
| `pointnext-s-gga.yaml` | `cfgs/s3dis/pointnext-s-gga.yaml` | GGA 训练配置 |

### 2.4 `gga.py` — GGA 核心模块

**技术**: 用表面法向角、法向投影、法向叉积、曲率作为注意力偏置，引导点云注意力关注同表面的点。

#### 2.4.1 `compute_normals(xyz, k=30)` — SVD 法向估计

```python
def compute_normals(xyz, k=30, chunk_size=2048):
    """SVD 法向估计
    1. k-NN 找邻居（分块避免 OOM）
    2. 计算局部协方差矩阵 (B, N, 3, 3)
    3. SVD 分解，最小奇异值方向 = 法向
    4. 最小奇异值/总和 = 曲率
    """
    idx, _ = knn_chunked(xyz, xyz, k, chunk_size)  # 分块 k-NN
    neighbors = gather(xyz, idx)                    # (B, 3, N, k)
    centered = neighbors - centroid                 # 中心化
    cov = centered^T @ centered / k                 # 协方差 (B, N, 3, 3)
    U, S, Vh = svd(cov)                             # SVD
    normals = Vh[:, :, -1, :]                       # 最小奇异值方向
    curvature = S[:, :, -1] / S.sum(dim=-1)         # 曲率比
    return normals, curvature
```

**技术要点**:
- **SVD 法向估计**: 经典几何处理方法，对每个点的 k 邻域做 PCA，最小特征向量即表面法向
- **分块 k-NN**: 复用路线 A 的 `knn_chunked`，支持大点云
- **曲率**: λ_min / Σλ，反映局部表面平坦程度（平面≈0，边缘/角落≈大）

#### 2.4.2 `GeometryGuidedAggregation` — GGA 注意力层

```python
class GeometryGuidedAggregation(nn.Module):
    """替换 LocalAggregation 的 GGA 层
    
    输入: p(B,N,3), f(B,C,N)
    输出: f_out(B,C_out,N)
    """
    
    def __init__(self, channels, ..., normal_k=30, geometry_dim=32,
                 use_curvature=True, use_adaptive_alpha=True):
        # 空间偏置 MLP: 相对位置(3) → geometry_dim
        self.spa_mlp = ConvBlock2d(3, geometry_dim)
        
        # 几何偏置 MLP: [法向角(1), 法向投影(1), 法向叉积(1), 曲率(1)] → geometry_dim
        geo_in = 3 + (1 if use_curvature else 0)
        self.geo_mlp = ConvBlock2d(geo_in, geometry_dim)
        
        # 自适应 alpha: 每点学 [0,1] 权重平衡空间 vs 几何
        if use_adaptive_alpha:
            self.alpha_mlp = Linear(C+1, geometry_dim) → Linear(geometry_dim, 1) → Sigmoid
        
        # 输出投影: geometry_dim → out_channels
        self.out_convs = ConvBlock2d(geometry_dim, out_channels)
    
    def forward(self, pf):
        p, f = pf
        
        # 1. 计算法向和曲率（无梯度）
        normals, curvature = compute_normals(p, k=self.normal_k)
        
        # 2. K-NN 分组
        idx = knn_chunked(p, p, K)
        
        # 3. 几何特征（K×K 对）
        normal_angle = n_i · n_j                          # 法向夹角余弦
        normal_proj = (p_i - p_j) · n_i                   # 法向投影距离
        normal_cross = ||n_i × n_j||                      # 法向差异
        curv_sum = κ_i + κ_j                              # 曲率联合
        
        # 4. 空间偏置 + 几何偏置
        spa_bias = self.spa_mlp(dp)                       # (B, geo_dim, N, K)
        geo_bias = self.geo_mlp([angle, proj, cross, κ])  # (B, geo_dim, N, K)
        
        # 5. 自适应融合
        alpha = sigmoid(MLP([f_i, κ_i]))                  # (B, 1, N, 1)
        total_bias = alpha * spa_bias + (1-alpha) * geo_bias
        
        # 6. 注意力聚合
        attn = softmax(total_bias * scale, dim=-1)        # (B, geo_dim, N, K)
        f_agg = (total_bias * attn).sum(dim=-1)            # (B, geo_dim, N)
        
        # 7. 输出投影
        f_out = self.out_convs(f_agg)                     # (B, C_out, N)
        return f_out
```

**4 个可消融组件**:

| 组件 | 含义 | 消融方式 |
|------|------|---------|
| 法向夹角 `n_i·n_j` | 同表面点法向相似→应互相 attend | `gga_args: use_curvature: False` |
| 法向投影 `(p_i-p_j)·n_i` | 沿法向的相对距离 | 修改 geo_mlp 输入维度 |
| 法向叉积 `||n_i×n_j||` | 法向方向差异 | 同上 |
| 自适应 α | 每点学空间/几何权重 | `use_adaptive_alpha: False` |

### 2.5 `pointnext_gga.py` — GGA 版 Encoder

**技术**: 继承 `PointNextEncoder`，重写 `_make_enc` 方法，在 InvResMLP 块中使用 GGA。

```python
class GGAInvResMLP(nn.Module):
    """InvResMLP with GGA replacing LocalAggregation"""
    def __init__(self, ..., use_gga=True, gga_args=None):
        if use_gga:
            self.convs = GeometryGuidedAggregation(gga_channels, **gga_args)
        else:
            self.convs = LocalAggregation(...)  # 回退到原始

class PointNextGGAEncoder(PointNextEncoder):
    """PointNext Encoder with GGA blocks"""
    def __init__(self, ..., use_gga=True, gga_args=None):
        block = GGAInvResMLP  # 替换 block 类型
        super().__init__(...)
    
    def _make_enc(self, block, ...):
        # 第一个块始终是 SetAbstraction（下采样），不改
        # 后续块用 GGAInvResMLP
        for i in range(1, blocks):
            layers.append(block(..., use_gga=self.use_gga, gga_args=self.gga_args))
```

### 2.6 `pointnext-s-gga.yaml` — 训练配置

```yaml
model:
  encoder_args:
    NAME: PointNextGGAEncoder  # 关键：用 GGA encoder
    use_gga: True
    gga_args:
      normal_k: 30           # 法向估计 k 邻居数
      geometry_dim: 32       # 几何 MLP 隐藏维
      use_curvature: True    # 启用曲率
      use_adaptive_alpha: True  # 启用自适应 α
```

### 2.7 实际训练结果（已跑 44 epoch 后停止）

| Epoch | train_miou | val_miou | 问题 |
|-------|-----------|---------|------|
| 1 | 28.84% | 29.55% | 起步 |
| 10 | 69.88% | 50.21% | 快速上升 |
| 25 | 79.77% | 53.18% | val 开始停滞 |
| 44 | 84.88% | 54.14% | **过拟合** (gap 30%) |

**结论**: PointNeXt-S + GGA 在 Area 5 上过拟合，val_miou 卡在 ~54%。原因：数据增强太弱 + GGA 增加参数加剧过拟合。决定换更强底座 PTv3。

---

## 3. 路线 C：PTv3 + GGA（当前方案）

### 3.1 目标

在 Point Transformer V3（CVPR'24 Oral, S3DIS Area5 73.6% mIoU）上插入 GGA，预期 74-76% mIoU。

### 3.2 技术架构

```
PTv3 (CVPR'24 Oral, Pointcept 框架)
  ├── Embedding (spconv SubMConv3d)                    ← 不改
  ├── Encoder (5 stages)
  │     ├── SerializedPooling (z-order/hilbert 下采样)  ← 不改
  │     └── Block × N
  │           ├── CPE (条件位置编码, spconv)             ← 不改
  │           ├── SerializedAttention (K×K 注意力)       ← 替换为 GGASerializedAttention
  │           │     └── GGA: 法向+曲率+自适应α偏置        ← 创新点
  │           └── MLP (FFN)                              ← 不改
  └── Decoder (4 stages, 对称上采样)                     ← 不改
```

### 3.3 PTv3 vs PointNeXt 架构对比

| 维度 | PointNeXt-S | PTv3 |
|------|------------|------|
| 注意力 | 无（MLP+maxpool） | 序列化 K×K 自注意力 |
| 序列化 | 无 | z-order/hilbert 空间填充曲线 |
| patch 大小 | ball query 32 邻居 | 1024 点/patch（GGA 降至 128） |
| FlashAttention | 不适用 | 支持（GGA 需关闭） |
| 层数 | 5 stages × 1 block | 5 stages × (2,2,2,6,2) = 14 blocks |
| 通道 | 32→512 | 32→512 |
| S3DIS Area5 | ~68-70% | **73.6%** |
| 框架 | OpenPoints | Pointcept |

### 3.4 新增文件

| 文件 | 路径 | 技术说明 |
|------|------|---------|
| `model_gga.py` | `pointcept/models/point-transformer-v3/model_gga.py` | PTv3+GGA 完整模型（~500 行） |
| `semseg-pt-v3m1-0-gga.py` | `configs/s3dis/semseg-pt-v3m1-0-gga.py` | PTv3+GGA 训练配置 |
| `convert_s3dis.py` | 工具脚本 | npy→Pointcept 目录格式转换 |
| `install_ptv3_gga.sh` | 安装脚本 | 服务器一键安装 |

### 3.5 `model_gga.py` — PTv3 + GGA 完整模型

#### 3.5.1 核心创新：`compute_patch_normals(coord_patch, k=16)`

**技术**: 在 PTv3 的序列化 patch 内做 SVD 法向估计。

**关键洞察**: PTv3 通过 z-order/hilbert 曲线序列化点云，patch 内的点**空间局部**——所以 patch 内的 k-NN 法向估计是有效的。

```python
def compute_patch_normals(coord_patch, k=16):
    """在序列化 patch 内计算法向
    
    coord_patch: (N', K, 3) — N' 个 patch，每个 K 个点
    返回: normals (N', K, 3), curvature (N', K, 1)
    
    与 PointNeXt 版 GGA 的区别：
    - PointNeXt: 全局 k-NN（在整个点云中找邻居）
    - PTv3: patch 内 k-NN（在 K=128 个点中找邻居，更局部更精确）
    """
    N, K, _ = coord_patch.shape
    k_actual = min(k, K)  # k 不能超过 patch 大小
    
    # patch 内 pairwise 距离
    dist = torch.cdist(coord_patch, coord_patch)  # (N', K, K)
    _, knn_idx = dist.topk(k_actual, dim=-1, largest=False)
    
    # SVD 法向估计（同 PointNeXt 版 GGA）
    neighbors = gather(coord_patch, knn_idx)
    cov = centered^T @ centered / k_actual
    U, S, Vh = svd(cov)
    normals = Vh[:, :, -1, :]
    curvature = S[:, :, -1] / S.sum(dim=-1)
    return normals, curvature
```

#### 3.5.2 `GGABias` — 几何注意力偏置模块

**技术**: 为 PTv3 的 K×K 注意力矩阵注入几何偏置。

```python
class GGABias(nn.Module):
    """计算 K×K 几何注意力偏置
    
    输入: coord_patch (N', K, 3), feat_patch (N', K, C)
    输出: geo_bias (N', H, K, K), alpha (N', K, 1)
    """
    
    def forward(self, coord_patch, feat_patch):
        # 1. 法向 + 曲率
        normals, curvature = compute_patch_normals(coord_patch)
        
        # 2. K×K 几何特征
        normal_angle = bmm(normals, normals.T)        # (N', K, K) 法向夹角
        rel_pos = p_i - p_j                            # (N', K, K, 3) 相对位置
        normal_proj = (rel_pos * n_i).sum(-1)          # (N', K, K) 法向投影
        normal_cross = cross(n_i, n_j).norm(-1)        # (N', K, K) 法向叉积
        curv_sum = κ_i + κ_j                            # (N', K, K) 曲率联合
        
        # 3. 投影到 H 个头
        geo_bias = geo_mlp([angle, proj, cross, κ])    # (N', K, K, H) → (N', H, K, K)
        
        # 4. 自适应 alpha
        alpha = sigmoid(MLP([feat, κ]))                 # (N', K, 1)
        
        return geo_bias * scale, alpha
```

#### 3.5.3 `GGASerializedAttention` — GGA 增强注意力

**技术**: 替换 PTv3 的 `SerializedAttention`，在 `Q@K^T` 之后、`softmax` 之前注入 GGA 偏置。

```python
class GGASerializedAttention(PointModule):
    def forward(self, point):
        # ... QKV 计算（同 PTv3 原版）...
        attn = (q * scale) @ k.transpose(-2, -1)  # (N', H, K, K)
        
        # === GGA 注入点 ===
        if self.enable_gga:
            coord_patch = point.coord[order].reshape(-1, K, 3)
            feat_patch = point.feat[order].reshape(-1, K, C)
            geo_bias, alpha = self.gga(coord_patch, feat_patch)
            
            if alpha is not None:
                # 自适应融合: alpha 控制几何偏置强度
                attn = attn + alpha.unsqueeze(1) * geo_bias
            else:
                attn = attn + 0.5 * geo_bias
        # === GGA 结束 ===
        
        attn = softmax(attn)
        feat = (attn @ v)...
```

**关键设计决策**:
- **必须关闭 FlashAttention**: FlashAttention 是黑盒，无法注入自定义偏置。GGA 用手动注意力路径。
- **patch_size 从 1024 降至 128**: GGA 在每个 patch 内做 K×K 法向计算，K=128 时 K×K=16384，比 K=1024 的 1048576 省 64 倍内存。
- **RPE 保留**: S3DIS 依赖 RPE（相对位置编码），GGA 与 RPE 正交可叠加。

#### 3.5.4 `GGABlock` — GGA 增强残差块

```python
class GGABlock(PointModule):
    """PTv3 Block with GGA attention"""
    def __init__(self, ..., enable_gga=True, geometry_dim=32, ...):
        self.attn = GGASerializedAttention(
            ..., enable_gga=enable_gga, geometry_dim=geometry_dim,
            use_curvature=use_curvature, use_adaptive_alpha=use_adaptive_alpha,
        )
        # 其余（CPE, norm, MLP, drop_path）同 PTv3 原版
```

#### 3.5.5 `PointTransformerV3GGA` — 主模型

```python
class PointTransformerV3GGA(PointModule):
    """PTv3 with GGA — 仅替换 Block 为 GGABlock"""
    def __init__(self, ..., enable_gga=True, geometry_dim=32, ...):
        enable_flash = False  # GGA 必须关闭 FlashAttention
        # 其余同 PTv3，但用 GGABlock 替代 Block
        for i in range(enc_depths[s]):
            enc.add(GGABlock(..., enable_gga=enable_gga, ...))
```

### 3.6 `semseg-pt-v3m1-0-gga.py` — 配置文件

**关键配置项**:

```python
model = dict(
    name="PointTransformerV3GGA",
    enc_patch_size=(128, 128, 128, 128, 128),  # 降至 128（原 1024）
    dec_patch_size=(128, 128, 128, 128),
    enable_rpe=True,         # S3DIS 需要 RPE
    enable_flash=False,      # GGA 关闭 FlashAttention
    enable_gga=True,         # 启用 GGA
    geometry_dim=32,         # 几何 MLP 隐藏维
    use_curvature=True,      # 启用曲率
    use_adaptive_alpha=True, # 启用自适应 α
    normal_k=16,             # patch 内法向估计 k
)

batch_size = 4  # 降至 4（GGA 的 K×K 偏置占显存）
```

### 3.7 `convert_s3dis.py` — 数据格式转换

**技术**: Pointcept 期望目录格式（每个房间一个目录，内含 coord.npy/color.npy/segment.npy），我们的数据是单文件 N×7。

```python
# 转换: Area_1_conferenceRoom_1.npy (N×7) → 
#        Area_1/conferenceRoom_1/coord.npy (N×3)
#        Area_1/conferenceRoom_1/color.npy (N×3)
#        Area_1/conferenceRoom_1/segment.npy (N,)
```

---

## 4. 三条路线技术对比

| 维度 | 路线 A (自研) | 路线 B (PointNeXt+GGA) | 路线 C (PTv3+GGA) |
|------|-------------|----------------------|-------------------|
| 底座 | PointTransformerV3 | PointNeXt-S | **PTv3** |
| 框架 | 自研代码 | OpenPoints | **Pointcept** |
| 注意力 | 局部 k-NN 标量注意力 | 无（MLP+maxpool） | **序列化 K×K 自注意力** |
| GGA 插入 | 未插入 | 替换 LocalAggregation | **注入 SerializedAttention** |
| 法向计算 | 全局 k-NN | 全局 k-NN | **patch 内 k-NN（更精确）** |
| FlashAttn | 不适用 | 不适用 | 关闭（GGA 需手动注意力） |
| S3DIS Area5 | 14% (7ep) | 54% (44ep, 过拟合) | **目标 74-76%** |
| 论文竞争力 | 无 | 边缘 | **可发 AAAI** |

---

## 5. GGA 模块技术细节汇总

### 5.1 GGA 的 4 个几何特征

| 特征 | 公式 | 物理含义 | 帮助分割的原因 |
|------|------|---------|--------------|
| 法向夹角 | `n_i · n_j` | 两点表面法向的余弦相似度 | 同表面的点法向相近→应互相 attend |
| 法向投影 | `(p_i - p_j) · n_i` | 相对位置在法向方向的分量 | 沿表面方向 vs 穿过表面的区分 |
| 法向叉积 | `‖n_i × n_j‖` | 法向方向差异 | 边缘/角落处法向突变→帮助辨界 |
| 曲率联合 | `κ_i + κ_j` | 两点局部表面变化程度之和 | 高曲率区域（边缘）需更精细注意力 |

### 5.2 自适应 α 融合

```python
α_i = Sigmoid(MLP([f_i, κ_i]))  # 每个点学一个 [0,1] 权重
attn = α_i * spatial_bias + (1 - α_i) * geometric_bias
```

**物理含义**: 
- 平面区域（低曲率）: α→大，更依赖空间偏置（几何信息少）
- 边缘/角落（高曲率）: α→小，更依赖几何偏置（几何信息丰富）

### 5.3 消融实验设计

| 实验 | 配置改动 | 验证什么 |
|------|---------|---------|
| Full GGA | 默认 | 完整效果 |
| w/o 自适应 α | `use_adaptive_alpha: False` | α 的作用 |
| w/o 曲率 | `use_curvature: False` | 曲率的作用 |
| w/o GGA | `enable_gga: False` | GGA 整体效果（=baseline） |
| k=8 vs k=16 vs k=32 | `normal_k: 8/16/32` | 法向估计精度影响 |
| patch=64 vs 128 vs 256 | `enc_patch_size` | patch 大小影响 |

---

## 6. 代码文件索引（快速查找）

### 路线 A 文件（在 `D:\BaiduNetdiskDownload\nn_learning\`）

| 文件 | 行数 | 关键改动行 | 技术 |
|------|------|----------|------|
| `train/config.py` | 92 | L8-22 (自适应), L25-42 (三档) | 显存自适应 |
| `data/data_utils.py` | 177 | L7-24 (增强函数), L42 (augment 标志), L138-145 (增强调用) | 数据增强 |
| `train/train.py` | 843 | L212-249 (AMP 前向+反向), L562-568 (to_half 修复) | 混合精度 |
| `models/PointTransformV3.py` | 222 | L22-37 (knn_chunked), L78-85 (gather 修复) | OOM 修复 |
| `train/eval.py` | 302 | L51-57 (架构从config), L121 (dim=2), L240-246 (参数名) | Bug 修复 |

### 路线 B 文件（在服务器 `/root/PointNeXt/openpoints/`）

| 文件 | 行数 | 关键部分 | 技术 |
|------|------|---------|------|
| `models/layers/gga.py` | ~250 | `compute_normals()`, `GeometryGuidedAggregation` | GGA 核心 |
| `models/backbone/pointnext_gga.py` | ~180 | `GGAInvResMLP`, `PointNextGGAEncoder` | GGA 集成 |
| `cfgs/s3dis/pointnext-s-gga.yaml` | ~50 | `use_gga: True`, `gga_args` | 训练配置 |

### 路线 C 文件（在 `C:\Users\wlc20\AppData\Local\Temp\opencode\ptv3_gga\`）

| 文件 | 行数 | 关键部分 | 技术 |
|------|------|---------|------|
| `model_gga.py` | ~500 | `compute_patch_normals()`, `GGABias`, `GGASerializedAttention`, `PointTransformerV3GGA` | PTv3+GGA 完整模型 |
| `semseg-pt-v3m1-0-gga.py` | ~100 | `enable_gga=True`, `patch_size=128` | Pointcept 配置 |
| `convert_s3dis.py` | ~70 | `parse_room_name()`, `convert()` | 数据格式转换 |
| `install_ptv3_gga.sh` | ~80 | clone + install + register + test | 一键安装 |

---

## 7. 服务器环境信息

| 项 | 值 |
|----|-----|
| 平台 | gpuhome.cc |
| GPU | RTX 4090, 24GB |
| CUDA | 12.8 |
| PyTorch | 2.11.0+cu128 |
| Python | 3.12.3 |
| SSH | `ssh root@hn01-ssh.gpuhome.cc -p 30779` (密码可能变化) |
| 数据盘 | `/root/rivermind-data/` (49GB, S3DIS npy 14GB) |
| 系统盘 | `/root/` (30GB) |
| PointNeXt | `/root/PointNeXt/` (已安装, 含 GGA) |
| Pointcept | 待安装 |

---

## 8. 快速操作指南

### 8.1 修改 GGA 参数

**调几何 MLP 维度**（影响 GGA 表达能力）:
```yaml
# 在 yaml 配置中
gga_args:
  geometry_dim: 64  # 从 32 调到 64（更强但更慢）
```

**调法向估计 k 值**（影响法向精度）:
```yaml
gga_args:
  normal_k: 32  # 从 16 调到 32（更精确但更慢）
```

**关闭自适应 α**（消融实验）:
```yaml
gga_args:
  use_adaptive_alpha: False
```

### 8.2 切换 baseline（不加 GGA）

**PTv3 baseline**（对比用）:
```bash
python3 tools/train.py -c configs/s3dis/semseg-pt-v3m1-0-rpe.py --gpus 1
```

**PointNeXt baseline**:
```bash
python3 examples/segmentation/main.py --cfg cfgs/s3dis/pointnext-s.yaml mode=train
```

### 8.3 数据增强调整

**加旋转增强**（可能缓解过拟合）:
```yaml
# 在 pointnext-s-gga.yaml 的 datatransforms.train 中加 PointCloudRotation
train: [ChromaticAutoContrast, PointsToTensor, PointCloudScaling, PointCloudXYZAlign, 
        PointCloudRotation, PointCloudJitter, ChromaticDropGPU, ChromaticNormalize]
```

---

## 9. 参考文献

| 论文 | 会议 | 与本项目关系 |
|------|------|------------|
| PointNet | CVPR 2017 | 奠基，自研模型的理论起点 |
| PointNet++ | NeurIPS 2017 | FPS 采样来源 |
| PointNeXt | NeurIPS 2022 | 路线 B 底座 |
| Point Transformer V3 | CVPR 2024 Oral | 路线 C 底座（SOTA） |
| Point Transformer | ICCV 2021 | 自研模型同名参照 |
| S3DIS | CVPR 2016 | 数据集 |

---

*文档生成时间: 2026-07-07*
*项目: 基于人型机器人的室内场景点云分割的设计与实现*
