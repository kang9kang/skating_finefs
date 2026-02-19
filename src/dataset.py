import os
import json
import re
import numpy as np
from torch.utils.data import Dataset
import random

class SkatingDataset(Dataset):
    """
    用于加载花样滑冰骨架和标注数据的数据集类。
    每个技术动作（element）作为一个独立的样本。
    """
    def __init__(self, data_root, max_seq_len=150, fps=25, augmentation_config=None):
        self.data_root = data_root
        self.skeleton_dir = os.path.join(data_root, 'skeleton')
        self.annotation_dir = os.path.join(data_root, 'annotation_pured')
        self.fps = fps
        self.max_seq_len = max_seq_len
        
        # 数据增强配置
        self.aug_cfg = augmentation_config if augmentation_config else {}
        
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

        # --- 数据增强 (仅在启用时应用) ---
        if self.aug_cfg.get('enabled', False):
            # 随机旋转
            rot_range = self.aug_cfg.get('rot_range', 0)
            if rot_range > 0:
                angle = random.uniform(-rot_range, rot_range)
                element_skeleton = self._rotate(element_skeleton, angle)
            
            # 随机抖动
            jitter_strength = self.aug_cfg.get('jitter_strength', 0)
            if jitter_strength > 0:
                noise = np.random.normal(0, jitter_strength, element_skeleton.shape)
                element_skeleton += noise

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

    def _rotate(self, skeleton, angle_degrees):
        """围绕 Y 轴旋转骨架。"""
        angle_rad = np.radians(angle_degrees)
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        # 旋转矩阵 (只旋转 X 和 Z 坐标)
        rotation_matrix = np.array([[c, 0, s],
                                    [0, 1, 0],
                                    [-s, 0, c]])
        # skeleton shape: (T, N, 3)
        # rotation_matrix shape: (3, 3)
        # 我们需要对每个时间步的每个节点应用旋转
        # (T, N, 3) @ (3, 3).T -> (T, N, 3)
        return skeleton @ rotation_matrix.T


class SkatingRepsDataset(SkatingDataset):
    """
    用于加载花样滑冰骨架和标注数据的数据集类。
    标签是跳跃的周数减1 (例如 1A -> 0, 2S -> 1, 3Lz -> 2, 4T -> 3)。
    继承自 SkatingDataset 以重用大部分逻辑。
    """
    def _create_label_map(self):
        """
        对于这个数据集，我们不需要一个 map。
        标签是直接从跳跃名称中计算得出的。
        """
        # 返回一个从周数到标签的映射，方便理解
        # 1周 -> 0, 2周 -> 1, 3周 -> 2, 4周 -> 3
        return {1: 0, 2: 1, 3: 2, 4: 3}

    def _get_element_label(self, element_name):
        """
        从 '3A', '4T' 等名称中提取周数并返回标签。
        标签 = 周数 - 1。
        """
        # 正则表达式查找跳跃类型前面的第一个数字
        match = re.search(r'^(\d)', element_name)
        if match:
            reps = int(match.group(1))
            if 1 <= reps <= 4:
                return reps - 1 # 标签 = 周数 - 1
        return None # 如果未找到或周数无效，则忽略此样本


class SkatingScoreDataset(SkatingDataset):
    """
    用于加载花样滑冰骨架和标注数据的数据集类。
    标签是技术动作的 'score_of_pannel'，用于回归任务。
    继承自 SkatingDataset 以重用大部分逻辑。
    """
    def _create_label_map(self):
        """对于回归任务，我们不需要标签映射。"""
        return None

    def _prepare_samples(self):
        """
        重写 _prepare_samples 以直接提取 'score_of_pannel'。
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
                time_str = element_details.get("time")
                score = element_details.get("score_of_pannel")
                
                # 确保时间和分数都存在
                if time_str is not None and score is not None:
                    # 样本格式: (骨架文件路径, 时间字符串, 分数)
                    # 分数是 float 类型
                    self.samples.append((skeleton_path, time_str, float(score)))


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
