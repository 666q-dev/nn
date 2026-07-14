import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号'-'显示为方块的问题

try:
    # 设置非交互式后端，避免GUI问题
    import matplotlib
    matplotlib.use('Agg')  # 使用Agg后端，无需GUI
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    PLOT_AVAILABLE = True
except ImportError as e:
    print(f"matplotlib导入失败: {e}")
    print("将仅执行数据处理，不生成图片")
    PLOT_AVAILABLE = False

def load_s3dis_data(file_path):
    """加载S3DIS格式的点云数据
    参数:
        file_path: S3DIS格式文件路径
    返回:
        points: 点云坐标 [N, 3]
        colors: 点云颜色 [N, 3]
        labels: 点云标签 [N] (如果文件没有标签, 返回全0数组)
    """
    data = np.loadtxt(file_path, delimiter=' ')
    points = data[:, :3]
    
    # 检查文件是否有颜色信息
    if data.shape[1] >= 6:
        colors = data[:, 3:6].astype(int)
    else:
        # 如果没有颜色信息，生成默认颜色
        colors = np.ones((points.shape[0], 3), dtype=int) * 128
    
    # 直接生成默认标签，避免访问不存在的列
    labels = np.zeros(points.shape[0], dtype=int)
    
    return points, colors, labels


def random_sampling(points, colors, labels, n_samples):
    """随机采样
    参数:
        points: 原始点云坐标 [N, 3]
        colors: 原始点云颜色 [N, 3]
        labels: 原始点云标签 [N]
        n_samples: 采样点数量
    返回:
        sampled_points: 采样后点云坐标 [n_samples, 3]
        sampled_colors: 采样后点云颜色 [n_samples, 3]
        sampled_labels: 采样后点云标签 [n_samples]
    """
    N = points.shape[0]
    indices = np.random.choice(N, n_samples, replace=False)
    return points[indices], colors[indices], labels[indices]


def farthest_point_sampling(points, colors, labels, n_samples):
    """最远点采样
    参数:
        points: 原始点云坐标 [N, 3]
        colors: 原始点云颜色 [N, 3]
        labels: 原始点云标签 [N]
        n_samples: 采样点数量
    返回:
        sampled_points: 采样后点云坐标 [n_samples, 3]
        sampled_colors: 采样后点云颜色 [n_samples, 3]
        sampled_labels: 采样后点云标签 [n_samples]
    """
    N, D = points.shape
    centroids = np.zeros((n_samples,), dtype=int)
    distances = np.ones((N,)) * np.inf
    
    # 随机选择第一个点
    centroids[0] = np.random.randint(N)
    
    for i in range(1, n_samples):
        # 计算所有点到最近中心点的距离
        current_point = points[centroids[i-1]]
        dist = np.sum((points - current_point) ** 2, axis=1)
        distances = np.minimum(distances, dist)
        
        # 选择距离最大的点作为下一个中心点
        centroids[i] = np.argmax(distances)
    
    return points[centroids], colors[centroids], labels[centroids]


def visualize_pointcloud_comparison(original_points, original_colors, 
                                   random_points, random_colors, 
                                   fps_points, fps_colors, 
                                   save_path=None):
    """可视化三种点云效果对比
    参数:
        original_points: 原始点云坐标
        original_colors: 原始点云颜色
        random_points: 随机采样点云坐标
        random_colors: 随机采样点云颜色
        fps_points: FPS采样点云坐标
        fps_colors: FPS采样点云颜色
        save_path: 图片保存路径
    """
    if not PLOT_AVAILABLE:
        print("matplotlib不可用，跳过可视化")
        return
    
    # 进一步减少原始点云数量，加快渲染
    original_points = original_points[:2000]  # 只取前2000个点
    original_colors = original_colors[:2000]
    
    # 归一化颜色到 [0, 1]
    original_colors = original_colors / 255.0
    random_colors = random_colors / 255.0
    fps_colors = fps_colors / 255.0
    
    # 创建画布
    fig = plt.figure(figsize=(18, 6))
    
    # 原始点云
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(original_points[:, 0], original_points[:, 1], original_points[:, 2], 
                c=original_colors, s=2, alpha=0.8)  # 增加点大小和透明度，使颜色更明显
    ax1.set_title('原始彩色点云\n({} 个点)'.format(original_points.shape[0]))
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.view_init(elev=30, azim=45)
    
    # 随机采样点云
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.scatter(random_points[:, 0], random_points[:, 1], random_points[:, 2], 
                c=random_colors, s=3, alpha=1.0)  # 增加点大小和透明度，使颜色更明显
    ax2.set_title('随机采样彩色点云\n({} 个点)'.format(random_points.shape[0]))
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.view_init(elev=30, azim=45)
    
    # FPS采样点云
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.scatter(fps_points[:, 0], fps_points[:, 1], fps_points[:, 2], 
                c=fps_colors, s=3, alpha=1.0)  # 增加点大小和透明度，使颜色更明显
    ax3.set_title('FPS采样彩色点云\n({} 个点)'.format(fps_points.shape[0]))
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.view_init(elev=30, azim=45)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=250, bbox_inches='tight')  # 增加dpi以提高图片质量
        print(f"彩色点云图片保存成功: {save_path}")
    else:
        plt.show()
    
    plt.close()  # 显式关闭图形，释放内存


def generate_s3dis_comparison(input_file, output_file, n_samples=2000):
    """生成S3DIS点云采样对比图片
    参数:
        input_file: 输入S3DIS格式文件路径
        output_file: 输出对比图片路径
        n_samples: 采样点数量
    """
    print(f"加载数据: {input_file}")
    if not os.path.exists(input_file):
        print(f"错误: 文件不存在 - {input_file}")
        return
    
    try:
        points, colors, labels = load_s3dis_data(input_file)
    except Exception as e:
        print(f"加载数据失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"原始点云数量: {points.shape[0]}")
    print(f"采样点数量: {n_samples}")
    
    # 随机采样
    print("执行随机采样...")
    try:
        random_points, random_colors, _ = random_sampling(points, colors, labels, n_samples)
    except Exception as e:
        print(f"随机采样失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # FPS采样
    print("执行FPS采样...")
    try:
        fps_points, fps_colors, _ = farthest_point_sampling(points, colors, labels, n_samples)
    except Exception as e:
        print(f"FPS采样失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 可视化对比
    print("生成对比图片...")
    try:
        # 原始点云取前5000个点以加快渲染
        visualize_pointcloud_comparison(
            points[:5000], colors[:5000],
            random_points, random_colors,
            fps_points, fps_colors,
            save_path=output_file
        )
    except Exception as e:
        print(f"可视化失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("生成完成!")


if __name__ == "__main__":
    # 使用用户指定的数据集文件
    input_file = "D:/nn_learning/data/raw/S3DIS/Area_1/conferenceRoom_1/conferenceRoom_1.txt"
    output_file = "D:/nn_learning/sampling_comparison.png"
    
    # 生成对比图片，减少采样点数量
    if os.path.exists(input_file):
        generate_s3dis_comparison(input_file, output_file, n_samples=1000)  # 减少到1000个点
    else:
        print("错误: 未找到S3DIS格式文件")
        print("请修改脚本中的input_file变量，指定正确的文件路径")