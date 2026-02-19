import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeBlock(nn.Module):
    """
    神经网络块，对图的每个节点独立应用时间卷积。
    """

    def __init__(self, in_channels, out_channels, kernel_size=3):
        """
        :param in_channels: 每个时间步每个节点的输入特征数。
        :param out_channels: 每个时间步每个节点的期望输出通道数。
        :param kernel_size: 1D时间卷积核的大小。
        """
        super(TimeBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv2 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv3 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))

    def forward(self, X):
        """
        :param X: 输入数据，形状为 (batch_size, num_nodes, num_timesteps, num_features=in_channels)
        :return: 输出数据，形状为 (batch_size, num_nodes, num_timesteps_out, num_features_out=out_channels)
        """
        # 转换为 NCHW 格式以进行卷积
        X = X.permute(0, 3, 1, 2)
        temp = self.conv1(X) + torch.sigmoid(self.conv2(X))
        out = F.relu(temp + self.conv3(X))
        # 从 NCHW 转换回 NHWC
        out = out.permute(0, 2, 3, 1)
        return out


class STGCNBlock(nn.Module):
    """
    神经网络块，依次应用时间卷积、图卷积和另一个时间卷积。
    """

    def __init__(self, in_channels, spatial_channels, out_channels,
                 num_nodes):
        """
        :param in_channels: 每个时间步每个节点的输入特征数。
        :param spatial_channels: 图卷积空间子块的输出通道数。
        :param out_channels: 每个时间步每个节点的期望输出特征数。
        :param num_nodes: 图中的节点数。
        """
        super(STGCNBlock, self).__init__()
        self.temporal1 = TimeBlock(in_channels=in_channels,
                                   out_channels=out_channels)
        self.Theta1 = nn.Parameter(torch.FloatTensor(out_channels,
                                                     spatial_channels))
        self.temporal2 = TimeBlock(in_channels=spatial_channels,
                                   out_channels=out_channels)
        self.batch_norm = nn.BatchNorm2d(num_nodes)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.Theta1.shape[1])
        self.Theta1.data.uniform_(-stdv, stdv)

    def forward(self, X, A_hat):
        """
        :param X: 输入数据，形状为 (batch_size, num_nodes, num_timesteps, num_features=in_channels)。
        :param A_hat: 归一化的邻接矩阵。
        :return: 输出数据，形状为 (batch_size, num_nodes, num_timesteps_out, num_features=out_channels)。
        """
        t = self.temporal1(X)
        lfs = torch.einsum("ij,jklm->kilm", [A_hat, t.permute(1, 0, 2, 3)])
        t2 = F.relu(torch.matmul(lfs, self.Theta1))
        t3 = self.temporal2(t2)
        return self.batch_norm(t3)


class STGCN(nn.Module):
    """
    时空图卷积网络 (STGCN)。
    输入形状应为 (batch_size, num_nodes, num_input_time_steps, num_features)。
    """

    def __init__(self, num_nodes, num_features, num_timesteps_input,
                 num_classes, num_blocks=2):
        """
        :param num_nodes: 图中的节点数。
        :param num_features: 每个时间步每个节点的特征数。
        :param num_timesteps_input: 输入网络的时间步数。
        :param num_classes: 最终分类任务的类别数。
        :param num_blocks: STGCNBlock 的层数。
        """
        super(STGCN, self).__init__()
        
        self.blocks = nn.ModuleList()
        # 第一个块的输入通道是 num_features
        self.blocks.append(STGCNBlock(in_channels=num_features, out_channels=64,
                                      spatial_channels=16, num_nodes=num_nodes))
        
        # 添加其余的块，输入通道为64
        for _ in range(num_blocks - 1):
            self.blocks.append(STGCNBlock(in_channels=64, out_channels=64,
                                          spatial_channels=16, num_nodes=num_nodes))

        self.last_temporal = TimeBlock(in_channels=64, out_channels=64)
        
        # 每个 STGCNBlock 包含2个时间卷积 (kernel=3)，时间维度减少 2 * (3-1) = 4
        # last_temporal 减少 (3-1) = 2
        # 总共减少的时间步 = num_blocks * 4 + 2
        time_reduction = num_blocks * 4 + 2
        final_time_steps = num_timesteps_input - time_reduction
        
        if final_time_steps <= 0:
            raise ValueError(f"输入时间步长 {num_timesteps_input} 太短，"
                             f"经过 {num_blocks} 个 STGCN 块和最后的 TimeBlock 后，"
                             f"时间维度变为 {final_time_steps}。请增加输入长度或减少块数。")

        self.fully = nn.Linear(final_time_steps * num_nodes * 64, num_classes)

    def forward(self, A_hat, X):
        """
        :param X: 输入数据，形状为 (batch_size, num_nodes, num_timesteps, num_features=in_channels)。
        :param A_hat: 归一化的邻接矩阵。
        """
        out = X
        for block in self.blocks:
            out = block(out, A_hat)
        
        out = self.last_temporal(out)
        
        # 将所有节点和时间步的特征展平以进行分类
        out = out.reshape((out.shape[0], -1))
        out = self.fully(out)
        return out


class STGCN_for_Regression(STGCN):
    """
    适用于骨架序列数据分数回归任务的时空图卷积网络。
    继承自 STGCN，但修改了输出头以进行回归。
    """
    def __init__(self, num_nodes, num_features, num_timesteps_input, num_blocks=2):
        """
        :param num_classes: 在这里被忽略，因为回归任务的输出维度固定为1。
        """
        # 调用父类的 __init__ 方法，但将 num_classes 硬编码为 1
        super().__init__(
            num_nodes=num_nodes,
            num_features=num_features,
            num_timesteps_input=num_timesteps_input,
            num_classes=1,  # 回归任务的输出维度是 1
            num_blocks=num_blocks
        )
        # 父类的 __init__ 已经正确计算了 final_time_steps 和全连接层的输入维度
        # 我们只需要用正确的输出维度 (1) 覆盖 self.fully 即可。
        
        # 重新计算 final_time_steps 和 in_features，以确保逻辑清晰
        time_reduction = num_blocks * 4 + 2
        final_time_steps = num_timesteps_input - time_reduction
        if final_time_steps <= 0:
            raise ValueError(f"输入时间步长 {num_timesteps_input} 太短。")
            
        in_features = final_time_steps * num_nodes * 64
        self.fully = nn.Linear(in_features, 1) # 输出维度为 1

    def forward(self, A_hat, X):
        # forward 方法与父类完全相同，可以直接调用
        return super().forward(A_hat, X)


def get_normalized_adj(A):
    """
    返回度归一化的邻接矩阵。
    """
    A = A + np.diag(np.ones(A.shape[0], dtype=np.float32))
    D = np.array(np.sum(A, axis=1)).reshape((-1,))
    D[D <= 10e-5] = 10e-5  # 防止除以零
    diag = np.reciprocal(np.sqrt(D))
    A_wave = np.multiply(np.multiply(diag.reshape((-1, 1)), A),
                         diag.reshape((1, -1)))
    return A_wave


if __name__ == '__main__':
    # --- 1. 定义模型和数据参数 ---
    num_nodes = 17
    num_features = 3
    num_timesteps_input = 150
    num_classes = 6
    batch_size = 32
    num_stgcn_blocks = 6 # <--- 在这里控制 STGCNBlock 的数量

    # --- 2. 实例化模型 ---
    print(f"正在创建具有 {num_stgcn_blocks} 个 STGCNBlock 的模型...")
    model = STGCN(num_nodes=num_nodes,
                  num_features=num_features,
                  num_timesteps_input=num_timesteps_input,
                  num_classes=num_classes,
                  num_blocks=num_stgcn_blocks) # <--- 传递块数
    print("--- 模型结构 ---")
    print(model)
    print("-" * 20)

    # --- 3. 创建模拟输入数据 ---
    # 定义骨架连接
    edges = [
        (0, 1), (1, 2), (2, 3),
        (0, 4), (4, 5), (5, 6),
        (0, 7), (7, 8), (8, 9), (9, 10),
        (8, 11), (11, 12), (12, 13),
        (8, 14), (14, 15), (15, 16)
    ]
    # 创建邻接矩阵
    A = np.zeros((num_nodes, num_nodes))
    for i, j in edges:
        A[i, j] = 1
        A[j, i] = 1  # 无向图

    # 归一化邻接矩阵并转换为Tensor
    A_hat = get_normalized_adj(A)
    A_hat = torch.from_numpy(A_hat).float()

    # 模拟的输入骨架数据 X
    X = torch.randn(batch_size, num_nodes, num_timesteps_input, num_features)

    print(f"\n--- 输入数据形状 ---")
    print(f"邻接矩阵 A_hat shape: {A_hat.shape}")
    print(f"输入张量 X shape:     {X.shape}")
    print("-" * 20)

    # --- 4. 执行前向传播测试 ---
    output = model(A_hat, X)
    print("\n--- 前向传播测试 ---")
    print("模型成功执行前向传播。")
    print(f"输出张量 output shape: {output.shape}")
    print(f"预期的输出形状:      ({batch_size}, {num_classes})")
    print("-" * 21)

    # 检查输出形状是否符合预期
    assert output.shape == (batch_size, num_classes)
    print("\n测试通过：输出形状符合预期！")


    print("\n\n" + "="*30)
    print("  回归模型 (STGCN_for_Regression) 测试")
    print("="*30)

    # --- 实例化回归模型 ---
    print(f"正在创建具有 {num_stgcn_blocks} 个 STGCNBlock 的回归模型...")
    regression_model = STGCN_for_Regression(
        num_nodes=num_nodes,
        num_features=num_features,
        num_timesteps_input=num_timesteps_input,
        num_blocks=num_stgcn_blocks
    )
    print("--- 回归模型结构 ---")
    print(regression_model)
    print("-" * 20)
    
    # --- 执行前向传播测试 ---
    # 使用与之前相同的模拟输入数据 A_hat 和 X
    reg_output = regression_model(A_hat, X)
    print("\n--- 回归模型前向传播测试 ---")
    print("模型成功执行前向传播。")
    print(f"输入张量 X shape: {X.shape}")
    print(f"输出张量 output shape: {reg_output.shape}")
    print(f"预期的输出形状:      ({batch_size}, 1)")
    print("-" * 21)

    # 检查输出形状是否符合预期
    assert reg_output.shape == (batch_size, 1)
    print("\n测试通过：回归模型输出形状符合预期！")

