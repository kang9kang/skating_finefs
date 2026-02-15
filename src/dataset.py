import os
import json
import re
import numpy as np
from torch.utils.data import Dataset

class SkatingDataset(Dataset):
    """
    用于加载花样滑冰骨架和标注数据的数据集类。
    每个技术动作（element）作为一个独立的样本。
    """
    def __init__(self, data_root, max_seq_len=150, fps=25):
        self.data_root = data_root
        self.skeleton_dir = os.path.join(data_root, 'skeleton')
        self.annotation_dir = os.path.join(data_root, 'annotation_pured')
        self.fps = fps
        self.max_seq_len = max_seq_len
        
        # 动作名称到标签的映射
        self.element_to_label_map = self._create_label_map()
        
        self.samples = []
        self._prepare_samples()

    def _create_label_map(self):
        """创建从动作类型到整数标签的映射。"""
        # 提取基础跳跃类型
        # 例如 '3Lz+3T' -> 'Lz', '4T' -> 'T'
        return {
            'A': 0, 'F': 1, 'Lo': 2, 'Lz': 3, 'S': 4, 'T': 5
        }

    def _parse_time(self, time_str):
        """
        解析时间字符串 "M1-S1,M2-S2" 并计算帧范围。
        例如 "0-22,0-25" -> (550, 625)
        """
        try:
            m1_s1, m2_s2 = time_str.split(',')
            m1, s1 = map(int, m1_s1.split('-'))
            m2, s2 = map(int, m2_s2.split('-'))
            
            start_frame = (m1 * 60 + s1) * self.fps
            end_frame = (m2 * 60 + s2) * self.fps
            return start_frame, end_frame
        except Exception as e:
            print(f"警告: 解析时间字符串 '{time_str}' 失败: {e}")
            return None, None

    def _get_element_label(self, element_name):
        """从 '3A', '4T', '3Lz+3T' 等名称中提取基础跳跃类型并返回标签。"""
        # 使用正则表达式查找跳跃类型
        # Lo|Lz 必须在 F|S|T|A 之前，以避免 'Lz' 被错误匹配为 'L'
        match = re.search(r'(Lo|Lz|F|S|T|A)', element_name)
        if match:
            jump_type = match.group(1)
            return self.element_to_label_map.get(jump_type)
        return None # 如果未找到匹配的跳跃类型

    def _prepare_samples(self):
        """
        准备样本列表。每个样本是一个技术动作。
        """
        skeleton_files = {os.path.splitext(f)[0] for f in os.listdir(self.skeleton_dir) if f.endswith('.npz')}
        annotation_files = {os.path.splitext(f)[0] for f in os.listdir(self.annotation_dir) if f.endswith('.json')}

        common_filenames = sorted(list(skeleton_files.intersection(annotation_files)), key=int)

        for filename in common_filenames:
            annotation_path = os.path.join(self.annotation_dir, filename + '.json')
            skeleton_path = os.path.join(self.skeleton_dir, filename + '.npz')

            with open(annotation_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            executed_elements = data.get("executed_element", {})
            for element_details in executed_elements.values():
                element_name = element_details.get("element")
                time_str = element_details.get("time")
                
                if not (element_name and time_str):
                    continue

                label = self._get_element_label(element_name)
                if label is not None:
                    # 样本格式: (骨架文件路径, 时间字符串, 标签)
                    self.samples.append((skeleton_path, time_str, label))

    def __len__(self):
        """
        返回数据集中技术动作的总数。
        """
        return len(self.samples)

    def __getitem__(self, idx):
        """
        获取并返回索引为 idx 的技术动作样本。

        返回:
            tuple: (element_skeleton, label)
                   - element_skeleton (np.ndarray): 对应动作时间范围的骨架数据。
                   - label (int): 动作的整数标签。
        """
        skeleton_path, time_str, label = self.samples[idx]

        start_frame, end_frame = self._parse_time(time_str)
        
        if start_frame is None or end_frame is None:
            # 如果时间解析失败，返回一个空数据，需要在 DataLoader 中处理
            return np.zeros((self.max_seq_len, 1, 1)), -1

        with np.load(skeleton_path) as npz_file:
            full_skeleton = npz_file['reconstruction']
        
        # 根据计算出的帧范围切片骨架数据
        element_skeleton = full_skeleton[start_frame:end_frame]

        # --- Padding 和 Truncating ---
        seq_len = element_skeleton.shape[0]
        if seq_len < self.max_seq_len:
            # 如果序列太短，进行填充
            pad_width = self.max_seq_len - seq_len
            # 在序列的末尾（时间维度）用0填充
            padding = ((0, pad_width), (0, 0), (0, 0))
            element_skeleton = np.pad(element_skeleton, padding, mode='constant', constant_values=0)
        elif seq_len > self.max_seq_len:
            # 如果序列太长，进行截断
            element_skeleton = element_skeleton[:self.max_seq_len, :, :]

        # 交换时间和节点维度以匹配模型输入 (num_nodes, num_timesteps, num_features)
        element_skeleton = np.swapaxes(element_skeleton, 0, 1)

        return element_skeleton, label

if __name__ == '__main__':
    data_root_path = './data'
    if not os.path.exists(data_root_path):
        print(f"错误: 数据目录 '{data_root_path}' 不存在。")
    else:
        try:
            # 创建数据集实例时，指定一个最大序列长度
            max_len = 150 
            dataset = SkatingDataset(data_root=data_root_path, max_seq_len=max_len)
            
            if len(dataset) == 0:
                print("数据集中没有找到可用的技术动作样本。")
            else:
                print(f"成功加载数据集，共找到 {len(dataset)} 个技术动作样本。")
                print(f"所有样本将被填充或截断至长度 {max_len}。")
                
                print("\n--- 遍历所有样本 ---")
                all_shapes_correct = True
                for i in range(len(dataset)):
                    element_skeleton, label = dataset[i]
                    # 检查交换后的形状 (num_nodes, num_timesteps)
                    if element_skeleton.shape[1] != max_len:
                        print(f"错误! 样本 {i}: 形状为 {element_skeleton.shape}, 时间维度未能正确处理到长度 {max_len}。")
                        all_shapes_correct = False
                        break
                
                if all_shapes_correct:
                    print("所有样本形状检查通过！")
                    # 打印第一个样本以供验证
                    element_skeleton, label = dataset[0]
                    print(f"样本 0: 骨架形状 (节点, 时间, 特征)={element_skeleton.shape}, 标签={label}")


        except Exception as e:
            print(f"加载或遍历数据集时发生错误: {e}")
