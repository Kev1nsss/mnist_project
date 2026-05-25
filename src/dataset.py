import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import ssl

# 消除 SSL 验证报错的代码
ssl._create_default_https_context = ssl._create_unverified_context

def get_data_loaders(data_dir='./data', batch_size=256):
    """
    加载 MNIST 数据集并返回 DataLoaders
    注意：默认 data_dir 为 '../data'，因为这个脚本在 src/ 目录下运行
    """
    transform = transforms.Compose([transforms.ToTensor()])

    # 下载并加载数据集 (如果已下载则自动跳过)
    train_data = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_data = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, len(test_data)