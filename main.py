import os
import sys
import argparse
import torch
import numpy as np
import logging

# 导入训练和评估函数
from train.train import run_training
from train.eval import main as evaluate_main  
# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('main')

def parse_args():
    parser = argparse.ArgumentParser(description='点云分割系统主入口')
    # 模式选择
    parser.add_argument('mode', choices=['train', 'eval'], nargs='?', default='train',
                        help='运行模式: train (训练模型) 或 eval (评估模型) (默认: train)')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批处理大小')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='学习率')
    parser.add_argument('--test_area', type=int, default=5,
                        help='测试区域编号 (1-6)')
    parser.add_argument('--resume', type=str, default=None,
                        help='从检查点恢复训练')
    parser.add_argument('--use_denoiser', action='store_true', default=False,
                        help='是否使用去噪器')
    parser.add_argument('--sample_method', choices=['random', 'fps'], default=None,
                        help='点云采样方法，默认使用train/config.py中的配置')
    parser.add_argument('--no_color', action='store_true',
                        help='只使用xyz坐标，不使用RGB颜色特征')
    
    # 评估参数
    parser.add_argument('--model_path', type=str, default=None,
                        help='要评估的模型路径')
    parser.add_argument('--denoiser_path', type=str, default=None,
                        help='去噪器模型路径')
    parser.add_argument('--visualize', action='store_true',
                        help='是否可视化预测结果')
    parser.add_argument('--save_visualizations', action='store_true',
                        help='是否保存可视化结果')
    
    # 通用参数
    parser.add_argument('--device', type=str, default=None,
                        help='运行设备 (cuda 或 cpu)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    # 同时支持下划线和连字符格式的参数
    parser.add_argument('--sample_test', '--sample-test', action='store_true',
                        help='是否只运行少量样本进行测试 (5组数据)')
    
    return parser.parse_args()

def set_random_seed(seed):
    """设置随机种子以确保可重复性"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def check_requirements():
    import open3d
    import torch
    import numpy
    import matplotlib
    import tqdm
    return True

def train_model(args):
    # 添加项目根目录到Python路径
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    
    from train.train import train_model as run_training
    
    # 导入配置
    from train.config import (
        DEVICE, NUM_POINTS, DATA_ROOT, MODEL_SAVE_PATH,
        USE_DENOISER, SAMPLE_METHOD
    )
    
    # 覆盖配置
    device = args.device if args.device else DEVICE
    
    logger.info(f'开始训练模型')
    logger.info(f'设备: {device}')
    logger.info(f'训练轮数: {args.epochs}')
    logger.info(f'批处理大小: {args.batch_size}')
    logger.info(f'学习率: {args.lr}')
    logger.info(f'测试区域: {args.test_area}')
    logger.info(f'是否使用去噪器: {args.use_denoiser}')
    
    # 运行训练
    run_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        test_area=args.test_area,
        device=device,
        resume_path=args.resume,
        use_denoiser=args.use_denoiser,
        sample_test=getattr(args, 'sample_test', False),
        sample_method=args.sample_method,
        use_color=not args.no_color
    )

def evaluate_model(args):
    # 检查模型路径
    if not args.model_path:
        logger.error('评估模式需要提供 --model_path 参数')
        sys.exit(1)
    
    # 添加项目根目录到Python路径
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    
    # 构建评估命令
    cmd = [
        sys.executable,
        os.path.join('train', 'eval.py'),
        '--model_path', args.model_path,
        '--test_area', str(args.test_area),
        '--batch_size', str(args.batch_size)
    ]
    
    # 添加可选参数
    if args.denoiser_path:
        cmd.extend(['--denoiser_path', args.denoiser_path])
    if args.visualize:
        cmd.append('--visualize')
    if args.save_visualizations:
        cmd.append('--save_visualizations')
    
    # 运行评估
    logger.info(f'开始评估模型: {args.model_path}')
    try:
        # 确保eval.py存在
        if not os.path.exists(os.path.join('train', 'eval.py')):
            logger.error('评估脚本不存在: train/eval.py')
            sys.exit(1)
            
        import subprocess
        subprocess.run(cmd, check=True)
        logger.info('评估完成!')
    except subprocess.CalledProcessError as e:
        logger.error(f'评估失败: {e}')
        sys.exit(1)

def main():
    # 检查依赖项
    if not check_requirements():
        sys.exit(1)
    # 解析参数
    args = parse_args()
    
    # 设置随机种子
    set_random_seed(args.seed)
    # 根据模式运行
    if args.mode == 'train':
        # 覆盖配置
        device = args.device if args.device else 'cpu'
        logger.info(f'开始训练模型')
        logger.info(f'设备: {device}')
        logger.info(f'训练轮数: {args.epochs}')
        logger.info(f'批处理大小: {args.batch_size}')
        logger.info(f'学习率: {args.lr}')
        logger.info(f'测试区域: {args.test_area}')
        logger.info(f'是否使用去噪器: {args.use_denoiser}')
        logger.info(f'采样方法: {args.sample_method if args.sample_method else "config"}')
        logger.info(f'是否使用颜色: {not args.no_color}')
        # 直接运行训练
        run_training(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            test_area=args.test_area,
            device=device,
            resume_path=args.resume,
            use_denoiser=args.use_denoiser,
            sample_test=args.sample_test,
            sample_method=args.sample_method,
            use_color=not args.no_color
        )
        logger.info('训练完成')
    elif args.mode == 'eval':
        logger.info('开始评估模式')
        # 调用评估函数 - 为避免argparse冲突，使用subprocess运行eval.py
        if not args.model_path:
            logger.error('评估模式需要提供 --model_path 参数')
            sys.exit(1)
        
        # 构建评估命令
        cmd = [
            sys.executable,
            os.path.join('train', 'eval.py'),
            '--model_path', args.model_path,
            '--test_area', str(args.test_area),
            '--batch_size', str(args.batch_size)
        ]
        
        # 添加可选参数
        if args.denoiser_path:
            cmd.extend(['--denoiser_path', args.denoiser_path])
        if args.visualize:
            cmd.append('--visualize')
        if args.save_visualizations:
            cmd.append('--save_visualizations')
        
        # 运行评估
        try:
            import subprocess
            subprocess.run(cmd, check=True)
            logger.info('评估完成!')
        except subprocess.CalledProcessError as e:
            logger.error(f'评估失败: {e}')
            print(f'评估失败: {e}')
    else:
        logger.error(f'未知模式: {args.mode}')
        sys.exit(1)

if __name__ == '__main__':
    main()
