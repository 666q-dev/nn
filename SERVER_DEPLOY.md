# 4090 服务器部署检查清单

## 上传前本地确认

- [x] config.py 显存自适应（large/medium/small 三档自动切换）
- [x] PointTransformV3.py 修复 OOM（分块 k-NN + 高效 gather）
- [x] data_utils.py 加 4 种数据增强（旋转/缩放/抖动/RGB抖动）
- [x] train.py 启用混合精度（AMP）
- [x] CPU 前向测试通过
- [x] GPU medium 配置训练不 OOM（3.18GB）
- [x] GPU large 配置单样本不 OOM（1.46GB）

## 服务器操作步骤

### 1. 上传项目

```bash
# 从本地传到服务器（排除大文件）
scp -r nn_learning/ user@server:~/
# 或者用 rsync（更快，断点续传）
rsync -avz --exclude='saved_models/' --exclude='visualization_results/' --exclude='segmentation_results/' nn_learning/ user@server:~/nn_learning/
```

### 2. 环境安装

```bash
cd nn_learning
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install open3d matplotlib tqdm numpy scipy
```

### 3. 快速验证（5 样本，1 epoch，~1 分钟）

```bash
bash run_4090.sh sample_test
```
预期输出：
- `GPU VRAM: 24.0 GB` / `Config profile: large`
- `batch 0: loss=3.x, peak_mem=1.xGB`
- 训练 1 epoch 完成

### 4. 完整训练（~200 epoch，预计 6-10 小时）

```bash
bash run_4090.sh train
```
或手动指定参数：
```bash
python main.py train --epochs 200 --batch_size 8 --lr 1e-3 --device cuda
```

### 5. 评估

```bash
bash run_4090.sh eval
```

## 预期结果

| 阶段 | mIoU | 说明 |
|------|------|------|
| 当前 baseline | ~10.5% | CPU, 2048 点, 50 epoch |
| 路线 A 4090 | 35-45% | 8192 点, 200 epoch, +数据增强 |
| 路线 B PointNeXt | 68-70% | 强 backbone + GPU |
| 路线 B + GGA | 70-73% | 创新模块 |

## 故障排除

### OOM
```bash
# 降低 batch size
python main.py train --batch_size 4 --device cuda
# 或降低点数（改 config.py 的 large 档 num_points=4096）
```

### 数据找不到
```bash
# 确认 data/processed/ 有 .npy 文件
ls data/processed/*.npy | wc -l  # 应 >200
ls data/processed/train.txt      # 应有 222 行
```

### CUDA 版本不匹配
```bash
# 查看服务器 CUDA 版本
nvcc --version
nvidia-smi
# 按需安装对应版本 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu121  # CUDA 12.1
```
