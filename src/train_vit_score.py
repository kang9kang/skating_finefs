import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import numpy as np
import swanlab
import toml
import argparse
from datetime import datetime
import shutil

# 从您的项目中导入回归任务所需的模块
from dataset import SkatingScoreDataset
from vit import ViT_for_Regression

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
    aug_cfg = data_cfg.get('augmentation', {})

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
    DatasetClass = SkatingScoreDataset
    print("使用 SkatingScoreDataset (分数回归)")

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
        augmentation_config={}
    )
    
    # 对于回归任务，我们不能使用分层抽样，因为标签是连续的。使用常规的随机切分。
    indices = np.arange(len(full_dataset_for_train))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=train_cfg['validation_split'],
        random_state=42
    )

    train_dataset = Subset(full_dataset_for_train, train_indices)
    val_dataset = Subset(full_dataset_for_val, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=train_cfg['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=train_cfg['batch_size'], shuffle=False, num_workers=4)
    
    print(f"数据集加载完成。训练集样本数: {len(train_dataset)}, 验证集样本数: {len(val_dataset)}")

    # --- 4. 准备模型 ---
    print(f"正在将模型移动到设备: {DEVICE}")
    model = ViT_for_Regression(
        num_nodes=model_cfg['num_nodes'],
        num_features=model_cfg['num_features'],
        num_timesteps=data_cfg['max_seq_len'],
        dim=model_cfg['dim'],
        depth=model_cfg['depth'],
        heads=model_cfg['heads'],
        mlp_dim=model_cfg['mlp_dim'],
        dropout=model_cfg['dropout'],
        emb_dropout=model_cfg['emb_dropout']
    ).to(DEVICE)

    # --- 5. 定义损失函数和优化器 ---
    if loss_cfg.get('type') == 'MSELoss':
        print("使用 MSELoss (均方误差损失)")
        criterion = nn.MSELoss()
    else:
        print("警告: 未指定或不支持的损失函数，默认使用 MSELoss")
        criterion = nn.MSELoss()
        
    optimizer = optim.Adam(model.parameters(), lr=train_cfg['learning_rate'])

    # --- 6. 训练和验证循环 ---
    best_val_corr = -1.0 # 相关系数越大越好
    base_save_dir = paths_cfg['save_dir']
    os.makedirs(base_save_dir, exist_ok=True)

    print("\n开始训练...")
    for epoch in range(train_cfg['epochs']):
        # 训练
        model.train()
        running_loss = 0.0
        train_preds = []
        train_labels = []
        for i, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.float().to(DEVICE)
            # 回归任务的标签是 float 类型，需要调整形状
            labels = labels.float().unsqueeze(1).to(DEVICE)

            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()

            # 收集训练的预测值和真实值
            train_preds.append(outputs.detach().cpu().numpy())
            train_labels.append(labels.detach().cpu().numpy())
        
        avg_train_loss = running_loss / len(train_loader)
        
        # 计算训练集相关系数
        train_preds_flat = np.concatenate(train_preds).flatten()
        train_labels_flat = np.concatenate(train_labels).flatten()
        train_correlation = 0.0
        if len(train_preds_flat) > 1:
            train_correlation = np.corrcoef(train_preds_flat, train_labels_flat)[0, 1]

        swanlab.log({
            "train_loss (MSE)": avg_train_loss, 
            "train_correlation": train_correlation,
            "epoch": epoch
        })

        # 验证
        model.eval()
        val_loss = 0.0
        total_mae = 0.0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.float().to(DEVICE)
                labels = labels.float().unsqueeze(1).to(DEVICE)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                # 计算平均绝对误差 (MAE)
                total_mae += torch.abs(outputs - labels).sum().item()

                # 收集预测值和真实值用于计算相关系数
                all_preds.append(outputs.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        avg_val_loss = val_loss / len(val_loader)
        val_mae = total_mae / len(val_dataset)

        # 计算相关系数
        # 将列表展平为一维数组
        all_preds_flat = np.concatenate(all_preds).flatten()
        all_labels_flat = np.concatenate(all_labels).flatten()
        
        # 只有当样本数大于1时才能计算相关系数
        correlation = 0.0
        if len(all_preds_flat) > 1:
            correlation = np.corrcoef(all_preds_flat, all_labels_flat)[0, 1]

        swanlab.log({
            "val_loss (MSE)": avg_val_loss, 
            "val_MAE": val_mae, 
            "val_correlation": correlation,
            "epoch": epoch
        })
        
        print(f"Epoch [{epoch+1}/{train_cfg['epochs']}] | "
              f"Train Loss: {avg_train_loss:.4f} | Train Corr: {train_correlation:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | Val MAE: {val_mae:.4f} | Val Corr: {correlation:.4f}")

        # 保存最佳模型 (基于最高的相关系数)
        if correlation > best_val_corr:
            best_val_corr = correlation
            
            date_str = datetime.now().strftime('%Y%m%d')
            run_name = run.config.get("experiment_name") or "run"
            # 目录名中仍然可以保留 MAE 以供参考
            save_folder_name = f"{date_str}_{run_name}_corr_{correlation:.4f}_mae_{val_mae:.4f}"
            final_save_dir = os.path.join(base_save_dir, save_folder_name)
            os.makedirs(final_save_dir, exist_ok=True)

            best_model_path = os.path.join(final_save_dir, 'best_model.pth')
            config_save_path = os.path.join(final_save_dir, 'config.toml')

            torch.save(model.state_dict(), best_model_path)
            with open(config_save_path, 'w') as f:
                toml.dump(config, f)
            
            print(f"  -> 新的最佳模型已保存 (Corr={correlation:.4f}) 到: {final_save_dir}")

    print("\n训练完成！")
    swanlab.finish()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train ViT model for score regression.")
    parser.add_argument('--config', type=str, default='configs/vit_score.toml',
                        help='Path to the TOML configuration file for regression.')
    args = parser.parse_args()
    main(args.config)