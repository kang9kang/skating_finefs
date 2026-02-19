import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import numpy as np
import swanlab
import toml
import argparse
from datetime import datetime
import shutil

# 从您的项目中导入自定义模块
from dataset import SkatingDataset, SkatingRepsDataset  # <--- 导入两个数据集类
from stgcn import STGCN, get_normalized_adj

# --- Focal Loss 定义 ---
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def main(config_path):
    # --- 1. 加载配置 ---
    try:
        config = toml.load(config_path)
    except FileNotFoundError:
        print(f"错误: 配置文件 '{config_path}' 未找到。")
        return
    
    # 提取配置
    paths_cfg = config['paths']
    swanlab_cfg = config['swanlab']
    model_cfg = config['model']
    data_cfg = config['data']
    train_cfg = config['training']
    loss_cfg = config.get('loss', {})
    aug_cfg = data_cfg.get('augmentation', {})  # <--- 获取增强配置

    # 设备配置
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 2. 初始化 SwanLab ---
    run = swanlab.init(
        project=swanlab_cfg['project_name'],
        experiment_name=swanlab_cfg['experiment_name'],
        config={**model_cfg, **data_cfg, **train_cfg, **loss_cfg, "device": str(DEVICE)}
    )

    # --- 3. 准备数据 ---
    print("正在加载数据集...")
    
    # 根据配置动态选择 Dataset 类
    dataset_type = data_cfg.get("dataset_type", "type")  # 默认为 'type'
    if dataset_type == "reps":
        DatasetClass = SkatingRepsDataset
        print("使用 SkatingRepsDataset (周数分类)")
    else:
        DatasetClass = SkatingDataset
        print("使用 SkatingDataset (跳跃类型分类)")

    # 为训练集创建启用增强的数据集实例
    train_aug_cfg = aug_cfg if aug_cfg.get('enabled', False) else {}
    full_dataset_for_train = DatasetClass(
        data_root=paths_cfg['data_root'], 
        max_seq_len=data_cfg['max_seq_len'],
        augmentation_config=train_aug_cfg
    )
    print(f"数据增强已为训练集配置: {'启用' if train_aug_cfg else '禁用'}")

    # 为验证集创建禁用增强的数据集实例
    full_dataset_for_val = DatasetClass(
        data_root=paths_cfg['data_root'], 
        max_seq_len=data_cfg['max_seq_len'],
        augmentation_config={}  # 验证集总是禁用增强
    )
    
    # 使用分层抽样切分数据集
    labels = [sample[2] for sample in full_dataset_for_train.samples]
    indices = np.arange(len(labels))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=train_cfg['validation_split'],
        random_state=42,
        stratify=labels
    )

    # 根据索引创建 Subset
    train_dataset = Subset(full_dataset_for_train, train_indices)
    val_dataset = Subset(full_dataset_for_val, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=train_cfg['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=train_cfg['batch_size'], shuffle=False, num_workers=4)
    
    print(f"数据集加载完成。训练集样本数: {len(train_dataset)}, 验证集样本数: {len(val_dataset)}")

    # --- 4. 准备模型和邻接矩阵 ---
    print(f"正在将模型移动到设备: {DEVICE}")
    model = STGCN(
        num_nodes=model_cfg['num_nodes'],
        num_features=model_cfg['num_features'],
        num_timesteps_input=data_cfg['max_seq_len'],
        num_classes=model_cfg['num_classes'],
        num_blocks=model_cfg['num_stgcn_blocks']
    ).to(DEVICE)

    # 创建并归一化邻接矩阵
    edges = [
        (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), 
        (7, 8), (8, 9), (9, 10), (8, 11), (11, 12), (12, 13), 
        (8, 14), (14, 15), (15, 16)
    ]
    A = np.zeros((model_cfg['num_nodes'], model_cfg['num_nodes']))
    for i, j in edges:
        A[i, j] = 1
        A[j, i] = 1
    
    A_hat = get_normalized_adj(A)
    A_hat = torch.from_numpy(A_hat).float().to(DEVICE)

    # --- 5. 定义损失函数和优化器 ---
    if loss_cfg.get('type') == 'FocalLoss':
        print(f"使用 FocalLoss (alpha={loss_cfg['alpha']}, gamma={loss_cfg['gamma']})")
        criterion = FocalLoss(alpha=loss_cfg['alpha'], gamma=loss_cfg['gamma'])
    else:
        print("使用 CrossEntropyLoss")
        criterion = nn.CrossEntropyLoss()
        
    optimizer = optim.Adam(model.parameters(), lr=train_cfg['learning_rate'])

    # --- 6. 训练和验证循环 ---
    best_val_accuracy = 0.0
    # 主保存目录
    base_save_dir = paths_cfg['save_dir']
    os.makedirs(base_save_dir, exist_ok=True)

    print("\n开始训练...")
    for epoch in range(train_cfg['epochs']):
        # 训练
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        for i, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.float().to(DEVICE)
            labels = labels.long().to(DEVICE)

            optimizer.zero_grad()
            
            outputs = model(A_hat, inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()

            # 计算训练准确率
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        avg_train_loss = running_loss / len(train_loader)
        train_accuracy = 100 * train_correct / train_total
        swanlab.log({"train_loss": avg_train_loss, "train_accuracy": train_accuracy, "epoch": epoch})

        # 验证
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.float().to(DEVICE)
                labels = labels.long().to(DEVICE)
                
                outputs = model(A_hat, inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_accuracy = 100 * correct / total
        
        swanlab.log({"val_loss": avg_val_loss, "val_accuracy": val_accuracy, "epoch": epoch})
        
        print(f"Epoch [{epoch+1}/{train_cfg['epochs']}] | "
              f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.2f}% | "
              f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.2f}%")

        # 保存最佳模型
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            
            # 1. 创建新的保存目录
            date_str = datetime.now().strftime('%Y%m%d')
            # 使用 swanlab 的运行名称来确保唯一性
            run_name = run.config.get("experiment_name") or "run"
            save_folder_name = f"{date_str}_{run_name}_acc_{val_accuracy:.2f}"
            final_save_dir = os.path.join(base_save_dir, save_folder_name)
            os.makedirs(final_save_dir, exist_ok=True)

            # 2. 定义文件路径
            best_model_path = os.path.join(final_save_dir, 'best_model.pth')
            config_save_path = os.path.join(final_save_dir, 'config.toml')

            # 3. 保存模型权重
            torch.save(model.state_dict(), best_model_path)
            
            # 4. 将当前运行的配置字典写入新的 toml 文件
            with open(config_save_path, 'w') as f:
                toml.dump(config, f)
            
            print(f"  -> 新的最佳模型已保存到: {final_save_dir}")

    print("\n训练完成！")
    swanlab.finish()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train STGCN model for action recognition.")
    parser.add_argument('--config', type=str, default='configs/stgcn.toml',
                        help='Path to the TOML configuration file.')
    args = parser.parse_args()
    main(args.config)