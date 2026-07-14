#!/bin/bash
# 4090 服务器训练启动脚本
# 用法: bash run_4090.sh [train|eval|sample_test]
#   train       完整训练（large 配置，~200 epoch）
#   eval        评估已保存的最佳模型
#   sample_test 5 样本快速测试（验证环境）

set -e
cd "$(dirname "$0")"

echo "============================================"
echo "  S3DIS Point Cloud Segmentation - 4090"
echo "============================================"

# 检查 GPU
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}, VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GB')"

# 检查数据
if [ ! -d "data/processed" ] || [ -z "$(ls -A data/processed/*.npy 2>/dev/null)" ]; then
    echo "错误: data/processed/ 不存在或没有 .npy 文件"
    echo "请先运行数据预处理: python data/S3DIS-to-npy.py"
    exit 1
fi
echo "数据检查: OK"

MODE=${1:-sample_test}

case $MODE in
    sample_test)
        echo ">>> 快速测试模式（5 样本，1 epoch，验证环境）"
        python main.py train --epochs 1 --batch_size 4 --sample_test --device cuda
        ;;
    train)
        echo ">>> 完整训练模式（large 配置，自动检测 4090 24G）"
        echo ">>> 配置: N=8192, d=128, 8头, 6层, batch=8, 200 epoch"
        python main.py train --device cuda
        ;;
    eval)
        echo ">>> 评估模式"
        BEST_MODEL=$(ls -t saved_models/best_model_*.pth 2>/dev/null | head -1)
        if [ -z "$BEST_MODEL" ]; then
            echo "错误: saved_models/ 下没有 best_model_*.pth"
            exit 1
        fi
        echo "评估模型: $BEST_MODEL"
        python main.py eval --model_path "$BEST_MODEL" --device cuda
        ;;
    *)
        echo "用法: bash run_4090.sh [train|eval|sample_test]"
        exit 1
        ;;
esac

echo "============================================"
echo "  完成!"
echo "============================================"
