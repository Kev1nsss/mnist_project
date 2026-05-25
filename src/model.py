from torch import nn

# --- 模型 A：多层感知机 (MLP) ---
class MLP_Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                     # 把 1x28x28 拍扁成 784
            nn.Linear(784, 256), nn.ReLU(),   # 隐藏层
            nn.Linear(256, 10)                # 输出层
        )

    def forward(self, x):
        return self.net(x)

# --- 模型 B：卷积神经网络 (CNN) ---
class CNN_Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1), 
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)