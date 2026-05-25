import torch
from torch import nn
import time
import os

# 从同级模块导入我们自己写的代码
from dataset import get_data_loaders
from model import MLP_Net, CNN_Net

# 确保上一级的 models 文件夹存在，不存在则自动创建
os.makedirs('./models', exist_ok=True)

def train_and_test(model, name, train_loader, test_loader, test_data_len, epochs=5, lr=0.01):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用的计算设备: {device}")
    
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    
    print(f"\n========== 开始训练 {name} ==========")
    for epoch in range(epochs):
        model.train()
        start_time = time.time()
        
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        # 验证环节
        model.eval()
        correct = 0
        with torch.no_grad():
            for X, y in test_loader:
                X, y = X.to(device), y.to(device)
                pred = model(X)
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()
                
        acc = correct / test_data_len
        print(f"Epoch {epoch+1}/{epochs} | 耗时: {time.time()-start_time:.2f}s | 测试集准确率: {acc*100:.2f}%")

    # --- 训练结束，保存模型参数 (这是本脚本新增的核心功能) ---
    save_path = f"./models/{name.lower()}_best.pth"
    torch.save(model.state_dict(), save_path)
    print(f"🎉 {name} 训练完成！权重已保存至: {save_path}")

if __name__ == "__main__":
    # 1. 获取数据 (注意路径是 ./data)
    train_loader, test_loader, test_len = get_data_loaders(data_dir='./data')
    
    # 2. 实例化模型
    mlp_model = MLP_Net()
    cnn_model = CNN_Net()
    
    # 3. 开始训练
    train_and_test(mlp_model, "MLP", train_loader, test_loader, test_len, epochs=5)
    train_and_test(cnn_model, "CNN", train_loader, test_loader, test_len, epochs=5)