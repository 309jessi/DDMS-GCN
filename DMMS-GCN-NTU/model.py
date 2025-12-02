# wushunet/model.py
# WushuNet 核心模型定义

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np

# ---------------------------------
# 1. 动态图卷积 (我们的核心创新)
# ---------------------------------
class DynamicGraphConv(nn.Module):
    """
    动态图卷积: A_total = A_phys * W_edge + A_learn + A_dyn
    - 引入边重要性权重 W_edge（可训练）
    - 对 A_total 做行归一化以增强稳定性
    """
    def __init__(self, 
                 in_channels, 
                 out_channels, 
                 num_node,
                 A_phys, # 传入固定的物理图
                 edge_importance_weighting: bool = True):
        super().__init__()
        
        self.num_node = num_node
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_importance_weighting = edge_importance_weighting

        # 1. A_phys (物理图) - 固定，不参与训练
        self.register_buffer('A_phys', torch.tensor(A_phys, dtype=torch.float32))

        # 2. W_edge (边重要性权重)
        if self.edge_importance_weighting:
            self.W_edge = nn.Parameter(torch.ones(self.num_node, self.num_node))
        else:
            self.register_buffer('W_edge', torch.ones(self.num_node, self.num_node))

        # 3. A_learn (全局共享图) - 可训练
        self.A_learn = nn.Parameter(torch.zeros(self.num_node, self.num_node))
        nn.init.xavier_uniform_(self.A_learn)
        
        # 4. A_dyn (动态生成图)
        # 我们使用一个简单的注意力机制来生成 A_dyn
        # N, C, T, V -> N, C, T*V
        self.dyn_learner_conv_1 = nn.Conv1d(in_channels, in_channels // 4, 1)
        self.dyn_learner_conv_2 = nn.Conv1d(in_channels // 4, self.num_node * self.num_node, 1)
        
        # GCN 的权重
        self.gcn_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        

    def forward(self, x):
        # x shape: (N, C, T, V)
        N, C, T, V = x.shape
        
        # --- 生成 A_dyn ---
        # (N, C, T, V) -> (N, C, T*V)
        x_dyn = x.reshape(N, C, T * V)
        # (N, C, T*V) -> (N, C, 1) -> (N, C)
        x_dyn = F.adaptive_avg_pool1d(x_dyn, 1).squeeze(-1) # (N, C)
        
        # (N, C) -> (N, C//4) -> (N, V*V)
        x_dyn = F.relu(self.dyn_learner_conv_1(x_dyn.unsqueeze(-1))) # (N, C//4, 1)
        x_dyn = self.dyn_learner_conv_2(x_dyn).squeeze(-1) # (N, V*V)
        
        # (N, V*V) -> (N, V, V)
        A_dyn = x_dyn.reshape(N, self.num_node, self.num_node)
        # 归一化 (类似 Softmax，确保相关性在 0-1 之间)
        A_dyn = F.softmax(A_dyn, dim=-1)
        
        # --- 组合 A_total ---
        # A_phys (V, V) * W_edge (V, V) + A_learn (V, V) + A_dyn (N, V, V)
        # A_total shape (N, V, V)
        A_total = self.A_phys * self.W_edge + self.A_learn + A_dyn

        # 行归一化，提升训练稳定性
        A_total = torch.relu(A_total)
        A_total = A_total / (A_total.sum(dim=-1, keepdim=True) + 1e-6)
        # 为了正确广播到 (N, T, C, V) 形状，在时间维上扩展
        A_total = A_total.unsqueeze(1)  # (N, 1, V, V)

        # --- GCN 运算 ---
        # x_gcn = A @ X @ W
        # X @ W: (N, C, T, V) -> (N, C_out, T, V)
        x_gcn = self.gcn_conv(x)
        
        # A @ X: (N, T, C, V) @ (N, 1, V, V) -> (N, T, C, V)
        x_gcn = x_gcn.permute(0, 2, 1, 3)
        x_gcn = torch.matmul(x_gcn, A_total)
        x_gcn = x_gcn.permute(0, 2, 1, 3)
        
        return x_gcn


# ---------------------------------
# 2. 多尺度时序模块 (我们的核心创新)
# ---------------------------------
class MultiScaleTCN(nn.Module):
    """
    多尺度时序卷积 (Inception-style)
    """
    def __init__(self, in_channels, out_channels, kernel_sizes=[3, 5, 7], stride=1):
        super().__init__()
        
        self.num_branches = len(kernel_sizes)
        branch_channels = out_channels // self.num_branches
        
        if out_channels % self.num_branches != 0:
            raise ValueError("out_channels 必须能被 kernel_sizes 的数量整除")
            
        self.branches = nn.ModuleList()
        for k_size in kernel_sizes:
            padding = (k_size - 1) // 2
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels, 
                        branch_channels, 
                        kernel_size=(k_size, 1), 
                        stride=(stride, 1), 
                        padding=(padding, 0)
                    ),
                    nn.BatchNorm2d(branch_channels),
                    nn.ReLU()
                )
            )
            
        # 额外的 1x1 卷积用于调整通道数（如果 in != out）
        # (如果 stride != 1, 1x1 卷积也需要 stride)
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1)),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels or stride != 1 else lambda x: x


    def forward(self, x):
        # 残差连接
        res = self.residual(x)
        
        # 多尺度分支
        branch_outputs = []
        for branch in self.branches:
            branch_outputs.append(branch(x))
            
        # 组合
        out = torch.cat(branch_outputs, dim=1)
        out += res
        return F.relu(out)

# ---------------------------------
# 3. 基础 ST 模块 (GCN + TCN)
# ---------------------------------
class ST_Block(nn.Module):
    """
    基础的时空模块
    """
    def __init__(self, in_channels, out_channels, num_node, A_phys, stride=1,
                 edge_importance_weighting: bool = True):
        super().__init__()
        
        # 空间 GCN (我们的动态 GCN)
        self.gcn = DynamicGraphConv(in_channels, out_channels, num_node, A_phys,
                                    edge_importance_weighting=edge_importance_weighting)
        
        # 时序 TCN (我们的多尺度 TCN)
        # 注意: MultiScaleTCN 的 out_channels 必须是 3 (分支数) 的倍数
        # 我们在这里确保 GCN 的输出通道数和 TCN 的输入通道数一致
        tcn_out_channels = out_channels
        if out_channels % 3 != 0: # 假设 MultiScaleTCN 默认 3 分支
            tcn_out_channels = (out_channels // 3 + 1) * 3
        
        # 确保 GCN 的输出是 TCN 期望的输入
        if tcn_out_channels != out_channels:
            self.gcn_channel_adapter = nn.Conv2d(out_channels, tcn_out_channels, 1)
            out_channels = tcn_out_channels # 更新 out_channels
        else:
            self.gcn_channel_adapter = None
            
        self.tcn = MultiScaleTCN(out_channels, out_channels, kernel_sizes=[3, 5, 7], stride=stride)
        
        # 残差连接 (如果通道数或步长变化)
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = lambda x: x
            
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        res = self.residual(x)
        
        x_gcn = self.gcn(x)
        
        if self.gcn_channel_adapter:
            x_gcn = self.gcn_channel_adapter(x_gcn)
            
        x_tcn = self.tcn(x_gcn)
        
        # GCN -> BN -> TCN -> +RES -> ReLU
        # (AGCN/CTR-GCN 的标准流程)
        out = self.bn(x_tcn) # BN 在 TCN 之后, 残差相加之前
        out += res
        
        return F.relu(out)


# ---------------------------------
# 4. 主模型 WushuNet
# ---------------------------------
class WushuNet(nn.Module):
    """
    WushuNet: 动态多流多尺度时空图卷积网络
    """
    def __init__(self, 
                 in_channels,    # J, B, M 三流 (e.g., 3+3+3=9)
                 num_classes,
                 graph_args,
                 edge_importance_weighting=True,
                 dropout_p: float = 0.2):
        super().__init__()
        
        self.graph = graph_args['graph']
        self.num_node = self.graph.num_node
        A_phys = self.graph.A # (V, V) 物理图

        # 1. 输入数据 BN (非常重要)
        # (N, C, T, V)
        self.data_bn = nn.BatchNorm1d(in_channels * self.num_node)
        
        # 2. 骨干网络 (10 层 ST-Block)
        channels = [64, 64, 64, 64, 128, 128, 128, 256, 256, 256]
        strides = [1, 1, 1, 1, 2, 1, 1, 2, 1, 1] # 两次下采样
        
        self.backbone = nn.ModuleList()
        last_c = in_channels
        
        for i, (c, s) in enumerate(zip(channels, strides)):
            # 确保通道数是 3 的倍数 (为了 MultiScaleTCN)
            c = (c // 3 + 1) * 3 if c % 3 != 0 else c
            
            self.backbone.append(
                ST_Block(last_c, c, self.num_node, A_phys, stride=s,
                         edge_importance_weighting=edge_importance_weighting)
            )
            last_c = c
            
        # 3. 分类头
        self.dropout = nn.Dropout(p=dropout_p)
        self.fcn = nn.Conv2d(last_c, num_classes, kernel_size=1)

    def forward(self, x):
        # x: (N, C_in=9, T, V)
        N, C, T, V = x.shape
        
        # 1. Data BN
        # (N, C, T, V) -> (N, C*V, T)
        x = x.permute(0, 1, 3, 2).reshape(N, C * V, T)
        x = self.data_bn(x)
        # (N, C*V, T) -> (N, C, V, T) -> (N, C, T, V)
        x = x.reshape(N, C, V, T).permute(0, 1, 3, 2)
        
        # 2. Backbone
        for layer in self.backbone:
            x = layer(x)
            
        # 3. 分类
        # (N, C_out, T_out, V)
        
        # (N, C_out, T_out, V) -> (N, C_out, T_out, 1)
        x_pool = F.adaptive_avg_pool2d(x, (None, 1))
        
        # (N, C_out, T_out, 1) -> (N, C_out, 1, 1) (时序池化)
        x_pool = F.adaptive_avg_pool2d(x_pool, (1, 1))
        
        # 轻量正则化以缓解过拟合
        x_pool = self.dropout(x_pool)

        # (N, C_out, 1, 1) -> (N, num_classes, 1, 1)
        x_fcn = self.fcn(x_pool)
        
        # (N, num_classes, 1, 1) -> (N, num_classes)
        out = x_fcn.reshape(N, -1)
        
        return out