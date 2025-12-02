# wushunet/graph.py
# 定义骨架图结构：支持 MediaPipe(33) 与 NTU RGB+D(25)

import numpy as np

class WushuGraph:
    """
    骨架图邻接矩阵
    - layout='mediapipe': MediaPipe Pose 33 关键点
    - layout='ntu' 或 'ntu-rgb+d': NTU RGB+D 25 关键点
    """
    def __init__(self, layout='mediapipe', strategy='spatial'):
        self.layout = layout
        self.strategy = strategy

        if layout in ('ntu', 'ntu-rgb+d'):
            # NTU RGB+D: 25 关键点
            # 参考主流实现 (ST-GCN / CTR-GCN) 的骨架连边定义。
            # inward_ori_index 基于关节点编号（1-based）；此处转换为 0-based 并构造无向边。
            self.num_node = 25
            self.self_link = [(i, i) for i in range(self.num_node)]
            # 1-based 索引对（来自社区实现），转换为 0-based
            inward_1b = [
                (1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6), (8, 7),
                (9, 21), (10, 9), (11, 10), (12, 11), (13, 1), (14, 13), (15, 14), (16, 15),
                (17, 1), (18, 17), (19, 18), (20, 19), (22, 23), (23, 8), (24, 25), (25, 12)
            ]
            inward = [(i-1, j-1) for (i, j) in inward_1b]
            outward = [(j, i) for (i, j) in inward]
            self.neighbor_link = inward + outward
            self.edge = self.self_link + self.neighbor_link
            # 以 20(0-based: 20) spine_shoulder 或 1-based:21 作为中心较常见；保持与实现一致无需中心点
            self.center = 20
        else:
            # MediaPipe Pose: 33 关键点
            self.num_node = 33
            self.self_link = [(i, i) for i in range(self.num_node)]
            # POSE_CONNECTIONS（无向）
            self.neighbor_link = [
                (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
                (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19),
                (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20),
                (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25),
                (24, 26), (25, 27), (26, 28), (27, 29), (28, 30), (29, 31),
                (30, 32), (27, 31), (28, 32)
            ]
            self.edge = self.self_link + self.neighbor_link
            self.center = 11

        # 构建邻接矩阵
        self.A = self.get_adjacency_matrix(self.strategy)

    def get_adjacency_matrix(self, strategy):
        A = np.zeros((self.num_node, self.num_node))
        for i, j in self.edge:
            A[i, j] = 1
            A[j, i] = 1

        if strategy == 'spatial':
            # 空间划分策略 (ST-GCN) - 简单实现为归一化的 A
            # D = np.array(A.sum(1))
            # D_inv = np.power(D, -1).flatten()
            # D_inv[np.isinf(D_inv)] = 0.
            # D_mat_inv = np.diag(D_inv)
            # A_norm = D_mat_inv.dot(A)
            
            # 使用简单的对称归一化 A
            D = np.array(A.sum(1))
            D_inv_sqrt = np.power(D, -0.5)
            D_inv_sqrt[np.isinf(D_inv_sqrt)] = 0.
            D_mat = np.diag(D_inv_sqrt)
            A_norm = D_mat.dot(A).dot(D_mat)
            return A_norm
        
        elif strategy == 'uniform':
            # 均匀权重
            A = A / (A.sum(axis=1, keepdims=True) + 1e-6)
            return A
        
        else:
            raise ValueError("不支持的图策略: {}".format(strategy))

if __name__ == '__main__':
    graph = WushuGraph()
    print("节点数:", graph.num_node)
    print("物理邻接矩阵 A (shape):", graph.A.shape)
    # print(graph.A)