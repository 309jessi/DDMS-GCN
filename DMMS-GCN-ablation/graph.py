# wushunet/graph.py
# 定义 MediaPipe Pose (33 关键点) 的图结构

import numpy as np

class WushuGraph:
    """
    定义 MediaPipe Pose (33 关键点) 的图邻接矩阵
    参考: https://google.github.io/mediapipe/solutions/pose.html#pose_landmarks
    """
    def __init__(self, layout='mediapipe', strategy='spatial'):
        self.num_node = 33
        self.self_link = [(i, i) for i in range(self.num_node)]
        
        # 定义 MediaPipe 的 POSE_CONNECTIONS
        self.neighbor_link = [
            (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
            (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19),
            (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20),
            (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25),
            (24, 26), (25, 27), (26, 28), (27, 29), (28, 30), (29, 31),
            (30, 32), (27, 31), (28, 32)
        ]
        
        self.edge = self.self_link + self.neighbor_link
        self.center = 11 # 假设以 11 (left_hip) 和 12 (right_hip) 的中心为中心点
        
        # 构建邻接矩阵
        self.A = self.get_adjacency_matrix(strategy)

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