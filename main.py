import argparse
import os
import torch
from solver import Solver
from data_factory.data_loader import get_loader_segment  # 修正导入函数名


class Config:
    def __init__(self):
        # 新增数据路径配置（DCdetector风格）
        self.data_path = "dataset/PSM"  # 默认数据存放路径
        self.dataset = "PSM"  # 你的数据集是PSM

        # 任务配置
        self.task_name = None

        # 数据与模型参数
        self.win_size = 128
        self.step = 100  # 滑动窗口步长（DCdetector标准参数）
        self.patch_size = 32
        self.embed_dim = 64
        self.backbone_depth = 2

        # 任务类别数
        self.num_components = 5
        self.num_fault_types = 10
        self.num_locations = 8

        # 训练参数
        self.lr = 0.001
        self.weight_decay = 1e-5
        self.epochs = 20
        self.batch_size = 32

        # 设备与保存路径
        self.device = 'cpu'
        self.save_dir = './saved_models'


def parse_args():
    parser = argparse.ArgumentParser(description='Multi-task model based on DCdetector')

    # 新增数据路径参数
    parser.add_argument('--data_path', type=str, default="dataset/PSM", help='Path to dataset')
    parser.add_argument('--dataset', type=str, default="PSM", choices=['MSL', 'PSM'],
                        help='Dataset name (MSL/PSM)')

    # 任务配置
    parser.add_argument('--task', type=str, required=True,
                        choices=['remaining_life', 'component', 'fault_type', 'location'],
                        help='Task name')

    # 数据与模型参数
    parser.add_argument('--win_size', type=int, default=128, help='Window size')
    parser.add_argument('--step', type=int, default=100, help='Step size for sliding window')
    parser.add_argument('--patch_size', type=int, default=32, help='Patch size')
    parser.add_argument('--embed_dim', type=int, default=64, help='Embedding dimension')
    parser.add_argument('--backbone_depth', type=int, default=2, help='Backbone depth')

    # 训练参数
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')

    # 运行配置
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu/cuda)')
    parser.add_argument('--save_dir', type=str, default='./saved_models', help='Save directory')
    parser.add_argument('--do_train', action='store_true', help='Train model')
    parser.add_argument('--do_test', action='store_true', help='Test model')
    parser.add_argument('--model_path', type=str, default=None, help='Pretrained model path')

    return parser.parse_args()


def main():
    args = parse_args()

    # 初始化配置
    config = Config()
    config.task_name = args.task
    config.data_path = args.data_path
    config.dataset = args.dataset
    config.win_size = args.win_size
    config.step = args.step
    config.patch_size = args.patch_size
    config.embed_dim = args.embed_dim
    config.backbone_depth = args.backbone_depth
    config.lr = args.lr
    config.weight_decay = args.weight_decay
    config.batch_size = args.batch_size
    config.epochs = args.epochs
    config.device = args.device if torch.cuda.is_available() else 'cpu'
    config.save_dir = args.save_dir

    os.makedirs(config.save_dir, exist_ok=True)

    # 加载数据（适配DCdetector的get_loader_segment函数）
    print(f"Loading {config.dataset} dataset from {config.data_path}...")
    # 训练集
    train_loader = get_loader_segment(
        data_path=config.data_path,
        batch_size=config.batch_size,
        win_size=config.win_size,
        step=config.step,
        mode='train',  # 训练模式
        dataset=config.dataset
    )
    # 验证集
    val_loader = get_loader_segment(
        data_path=config.data_path,
        batch_size=config.batch_size,
        win_size=config.win_size,
        step=config.step,
        mode='val',  # 验证模式
        dataset=config.dataset
    )
    # 测试集
    test_loader = get_loader_segment(
        data_path=config.data_path,
        batch_size=config.batch_size,
        win_size=config.win_size,
        step=config.step,
        mode='test',  # 测试模式
        dataset=config.dataset
    )

    # 初始化solver并运行
    solver = Solver(config, train_loader, val_loader, test_loader)

    if args.do_train:
        solver.train()

    if args.do_test:
        print("\nStarting test...")
        model_path = args.model_path or os.path.join(config.save_dir, config.task_name, "best_model.pth")
        if os.path.exists(model_path):
            test_loss, metrics = solver.test(load_best=(args.model_path is None))
            print("\nTest Results:")
            print(f"Test Loss: {test_loss:.4f}")
            for name, value in metrics.items():
                print(f"Test {name}: {value:.4f}")
        else:
            print(f"Model file not found: {model_path}")


if __name__ == "__main__":
    main()
