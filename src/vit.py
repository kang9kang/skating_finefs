import torch
from torch import nn

class PreNorm(nn.Module):
    """
    在应用主模块（如 Attention 或 FeedForward）之前应用层归一化。
    """
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    """
    一个简单的多层感知机模块。
    """
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    """
    标准的多头自注意力模块。
    """
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: t.view(b, n, h, -1).transpose(1, 2), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = dots.softmax(dim=-1)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)

class Transformer(nn.Module):
    """
    Transformer 编码器块。
    """
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout = dropout))
            ]))
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x

class ViT(nn.Module):
    """
    适用于骨架序列数据的 Vision Transformer 模型。
    """
    def __init__(self, *, num_nodes, num_features, num_timesteps, num_classes, dim, depth, heads, mlp_dim, dim_head=64, dropout=0., emb_dropout=0.):
        """
        :param num_nodes: 骨架中的节点数。
        :param num_features: 每个节点的特征数。
        :param num_timesteps: 输入序列的时间步长。
        :param num_classes: 最终分类任务的类别数。
        :param dim: Transformer 的隐藏维度。
        :param depth: Transformer 编码器的层数。
        :param heads: 多头注意力机制的头数。
        :param mlp_dim: FeedForward 层的隐藏维度。
        :param dim_head: 每个注意力头的维度。
        :param dropout: Transformer 内部的 dropout 率。
        :param emb_dropout: 嵌入层的 dropout 率。
        """
        super().__init__()

        # 每个时间步的姿态展平后的维度
        pose_dim = num_nodes * num_features

        # 线性投射层，将每个姿态映射到 Transformer 的隐藏维度
        self.to_patch_embedding = nn.Sequential(
            nn.LayerNorm(pose_dim),
            nn.Linear(pose_dim, dim),
            nn.LayerNorm(dim),
        )

        # 可学习的位置编码，为每个时间步添加位置信息
        self.pos_embedding = nn.Parameter(torch.randn(1, num_timesteps + 1, dim))
        # 可学习的 [CLS] Token，用于最终的分类
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        # Transformer 编码器
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        # 分类头
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, x):
        """
        :param x: 输入数据，形状为 (batch_size, num_nodes, num_timesteps, num_features)
        """
        # 交换维度以匹配处理逻辑 (B, T, N, F)
        x = x.permute(0, 2, 1, 3)
        
        # 展平每个时间步的姿态 (B, T, N*F)
        x = x.flatten(2)
        
        # 线性投射到隐藏维度 (B, T, dim)
        x = self.to_patch_embedding(x)
        b, n, _ = x.shape

        # 在序列开头添加 CLS Token
        cls_tokens = self.cls_token.repeat(b, 1, 1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # 添加位置编码
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)

        # 通过 Transformer
        x = self.transformer(x)

        # 取出 CLS Token 的输出并通过分类头
        return self.mlp_head(x[:, 0])


class ViT_for_Regression(ViT):
    """
    适用于骨架序列数据分数回归任务的 Vision Transformer 模型。
    继承自 ViT，但修改了输出头以进行回归。
    """
    def __init__(self, *, num_nodes, num_features, num_timesteps, dim, depth, heads, mlp_dim, dim_head=64, dropout=0., emb_dropout=0.):
        """
        :param num_classes: 在这里被忽略，因为回归任务的输出维度固定为1。
        """
        # 调用父类的 __init__ 方法，但将 num_classes 硬编码为 1
        super().__init__(
            num_nodes=num_nodes,
            num_features=num_features,
            num_timesteps=num_timesteps,
            num_classes=1,  # 回归任务的输出维度是 1
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout
        )
        
        # 重新定义 mlp_head 以确保它不包含任何可能不适用于回归的激活函数
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 1)
        )

    def forward(self, x):
        # forward 方法与父类完全相同，可以直接调用
        return super().forward(x)


if __name__ == '__main__':
    # --- 1. 定义模型和数据参数 ---
    batch_size = 32
    num_nodes = 17
    num_features = 3
    num_timesteps_input = 150
    num_classes = 6

    # --- 2. 实例化 ViT 模型 ---
    model = ViT(
        num_nodes=num_nodes,
        num_features=num_features,
        num_timesteps=num_timesteps_input,
        num_classes=num_classes,
        dim=128,           # Transformer 隐藏维度
        depth=6,           # Transformer 层数
        heads=8,           # 注意力头数
        mlp_dim=256,       # FeedForward 隐藏维度
        dropout=0.1,
        emb_dropout=0.1
    )
    print("--- 模型结构 ---")
    # print(model) # 模型结构较长，可以选择性打印
    print("-" * 20)

    # --- 3. 创建模拟输入数据 ---
    # 输入形状: (batch_size, num_nodes, num_timesteps_input, num_features)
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

    # 检查输出形状是否符合预期
    assert output.shape == (batch_size, num_classes)
    print("\n测试通过：输出形状符合预期！")

    print("\n\n" + "="*30)
    print("  回归模型 (ViT_for_Regression) 测试")
    print("="*30)

    # --- 实例化回归模型 ---
    regression_model = ViT_for_Regression(
        num_nodes=num_nodes,
        num_features=num_features,
        num_timesteps=num_timesteps_input,
        dim=128,
        depth=6,
        heads=8,
        mlp_dim=256,
        dropout=0.1,
        emb_dropout=0.1
    )
    
    # --- 执行前向传播测试 ---
    # 使用与之前相同的模拟输入数据 X
    reg_output = regression_model(X)
    print("\n--- 回归模型前向传播测试 ---")
    print("模型成功执行前向传播。")
    print(f"输入张量 X shape: {X.shape}")
    print(f"输出张量 output shape: {reg_output.shape}")
    print(f"预期的输出形状:      ({batch_size}, 1)")
    print("-" * 21)

    # 检查输出形状是否符合预期
    assert reg_output.shape == (batch_size, 1)
    print("\n测试通过：回归模型输出形状符合预期！")