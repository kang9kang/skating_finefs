import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# TimeBlock 与 STGCN 中的完全相同，可以直接复用
class TimeBlock(nn.Module):
    """
    神经网络块，对图的每个节点独立应用时间卷积。
    """
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(TimeBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv2 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv3 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))

    def forward(self, X):
        """
        :param X: (batch_size, num_nodes, num_timesteps, num_features)
        """
        X = X.permute(0, 3, 1, 2) # (B, C, N, T)
        temp = self.conv1(X) + torch.sigmoid(self.conv2(X))
        out = F.relu(temp + self.conv3(X))
        out = out.permute(0, 2, 3, 1) # (B, N, T, C)
        return out

class InfoGCNBlock(nn.Module):
    """
    InfoGCN 块，动态计算邻接矩阵并执行图卷积。
    """
    def __init__(self, in_channels, spatial_channels, out_channels, num_nodes):
        super(InfoGCNBlock, self).__init__()
        self.temporal1 = TimeBlock(in_channels=in_channels, out_channels=out_channels)
        self.Theta1 = nn.Parameter(torch.FloatTensor(out_channels, spatial_channels))
        self.temporal2 = TimeBlock(in_channels=spatial_channels, out_channels=out_channels)
        self.batch_norm = nn.BatchNorm2d(num_nodes)
        
        # 用于生成邻接矩阵的MLP
        self.adj_mlp = nn.Sequential(
            nn.Linear(out_channels, out_channels // 2),
            nn.ReLU(),
            nn.Linear(out_channels // 2, out_channels)
        )
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.Theta1.shape[1])
        self.Theta1.data.uniform_(-stdv, stdv)

    def forward(self, X):
        """
        :param X: 输入数据 (batch_size, num_nodes, num_timesteps, num_features)
        :return: 输出数据 (batch_size, num_nodes, num_timesteps_out, num_features)
        """
        # 1. 时间卷积
        t = self.temporal1(X) # (B, N, T_out1, C_out)

        # 2. 动态生成邻接矩阵 A_hat
        # 使用时间维度上的平均特征来表示每个节点
        node_features = torch.mean(t, dim=2) # (B, N, C_out)
        
        # 通过MLP增强节点表示
        node_features_mlp = self.adj_mlp(node_features) # (B, N, C_out)
        
        # 计算节点间的相似度作为邻接矩阵
        # (B, N, C_out) x (B, C_out, N) -> (B, N, N)
        adj = torch.bmm(node_features_mlp, node_features_mlp.transpose(1, 2))
        
        # 使用 Softmax 进行归一化，得到 A_hat
        A_hat = F.softmax(adj, dim=2)

        # 3. 图卷积
        # (B, N, N) x (B, N, T_out1, C_out) -> (B, N, T_out1, C_out)
        lfs = torch.einsum("bij,bjlm->bilm", [A_hat, t])
        
        # 4. 特征变换和第二个时间卷积
        t2 = F.relu(torch.matmul(lfs, self.Theta1)) # (B, N, T_out1, C_spatial)
        t3 = self.temporal2(t2) # (B, N, T_out2, C_out)
        
        return self.batch_norm(t3)


class InfoGCN(nn.Module):
    """
    基于信息瓶颈的时空图卷积网络 (InfoGCN)。
    """
    def __init__(self, num_nodes, num_features, num_timesteps_input, num_classes, num_blocks=2):
        super(InfoGCN, self).__init__()
        
        self.blocks = nn.ModuleList()
        self.blocks.append(InfoGCNBlock(in_channels=num_features, out_channels=64,
                                        spatial_channels=16, num_nodes=num_nodes))
        
        for _ in range(num_blocks - 1):
            self.blocks.append(InfoGCNBlock(in_channels=64, out_channels=64,
                                            spatial_channels=16, num_nodes=num_nodes))

        self.last_temporal = TimeBlock(in_channels=64, out_channels=64)
        
        time_reduction = num_blocks * 4 + 2
        final_time_steps = num_timesteps_input - time_reduction
        
        if final_time_steps <= 0:
            raise ValueError(f"输入时间步长 {num_timesteps_input} 太短。")

        self.fully = nn.Linear(final_time_steps * num_nodes * 64, num_classes)

    def forward(self, X):
        """
        :param X: 输入数据 (batch_size, num_nodes, num_timesteps, num_features)
        """
        out = X
        for block in self.blocks:
            out = block(out) # InfoGCNBlock 不需要 A_hat
        
        out = self.last_temporal(out)
        out = out.reshape((out.shape[0], -1))
        out = self.fully(out)
        return out


class InfoGCN_for_Regression(InfoGCN):
    """
    适用于分数回归任务的 InfoGCN 模型。
    """
    def __init__(self, num_nodes, num_features, num_timesteps_input, num_blocks=2):
        super().__init__(
            num_nodes=num_nodes,
            num_features=num_features,
            num_timesteps_input=num_timesteps_input,
            num_classes=1,  # 回归任务输出维度为 1
            num_blocks=num_blocks
        )
        time_reduction = num_blocks * 4 + 2
        final_time_steps = num_timesteps_input - time_reduction
        if final_time_steps <= 0:
            raise ValueError(f"输入时间步长 {num_timesteps_input} 太短。")
            
        in_features = final_time_steps * num_nodes * 64
        self.fully = nn.Linear(in_features, 1)

    def forward(self, X):
        return super().forward(X)


if __name__ == '__main__':
    # --- 1. 定义模型和数据参数 ---
    num_nodes = 17
    num_features = 3
    num_timesteps_input = 150
    num_classes = 6
    batch_size = 32
    num_infogcn_blocks = 6

    # --- 2. 实例化分类模型 ---
    print("="*30)
    print("  分类模型 (InfoGCN) 测试")
    print("="*30)
    print(f"正在创建具有 {num_infogcn_blocks} 个 InfoGCNBlock 的模型...")
    model = InfoGCN(num_nodes=num_nodes,
                    num_features=num_features,
                    num_timesteps_input=num_timesteps_input,
                    num_classes=num_classes,
                    num_blocks=num_infogcn_blocks)
    print("--- 模型结构 ---")
    print(model)
    print("-" * 20)

    # --- 3. 创建模拟输入数据 ---
    X = torch.randn(batch_size, num_nodes, num_timesteps_input, num_features)
    print(f"\n--- 输入数据形状 ---")
    print(f"输入张量 X shape: {X.shape}")
    print("-" * 20)

    # --- 4. 执行前向传播测试 ---
    output = model(X)
    print("\n--- 前向传播测试 ---")
    print("模型成功执行前向传播。")
    print(f"输出张量 output shape: {output.shape}")
    print(f"预期的输出形状:      ({batch_size}, {num_classes})")
    print("-" * 21)
    assert output.shape == (batch_size, num_classes)
    print("\n测试通过：分类模型输出形状符合预期！")

    # --- 5. 实例化回归模型 ---
    print("\n\n" + "="*30)
    print("  回归模型 (InfoGCN_for_Regression) 测试")
    print("="*30)
    print(f"正在创建具有 {num_infogcn_blocks} 个 InfoGCNBlock 的回归模型...")
    regression_model = InfoGCN_for_Regression(
        num_nodes=num_nodes,
        num_features=num_features,
        num_timesteps_input=num_timesteps_input,
        num_blocks=num_infogcn_blocks
    )
    print("--- 回归模型结构 ---")
    print(regression_model)
    print("-" * 20)
    
    # --- 6. 执行回归模型前向传播测试 ---
    reg_output = regression_model(X)
    print("\n--- 回归模型前向传播测试 ---")
    print("模型成功执行前向传播。")
    print(f"输入张量 X shape: {X.shape}")
    print(f"输出张量 output shape: {reg_output.shape}")
    print(f"预期的输出形状:      ({batch_size}, 1)")
    print("-" * 21)
    assert reg_output.shape == (batch_size, 1)
    print("\n测试通过：回归模型输出形状符合预期！")