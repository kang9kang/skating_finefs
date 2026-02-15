import os
import json
from collections import defaultdict

def analyze_elements(annotation_dir):
    """
    分析标注目录中所有JSON文件，统计和映射滑冰技术动作。

    参数:
        annotation_dir (str): 包含标注JSON文件的目录路径。

    返回:
        tuple: 包含四个字典的元组
            - element_to_class (dict): 动作 -> 类别
            - element_to_label (dict): 动作 -> 标签
            - element_counts (dict): 动作 -> 出现次数
            - element_files (dict): 动作 -> [文件名列表]
    """
    if not os.path.isdir(annotation_dir):
        print(f"错误: 目录 '{annotation_dir}' 不存在。")
        return None, None, None, None

    element_to_class = {}
    element_counts = defaultdict(int)
    element_files = defaultdict(list)
    
    json_files = [f for f in os.listdir(annotation_dir) if f.endswith('.json')]
    if not json_files:
        print(f"警告: 在 '{annotation_dir}' 中没有找到JSON文件。")
        return {}, {}, {}, {}

    for filename in json_files:
        file_path = os.path.join(annotation_dir, filename)
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
                executed_elements = data.get("executed_element", {})
                for key, element_details in executed_elements.items():
                    element_name = element_details.get("element")
                    coarse_class = element_details.get("coarse_class")
                    
                    if element_name and coarse_class:
                        # 填充 动作 -> 类别 映射
                        if element_name not in element_to_class:
                            element_to_class[element_name] = coarse_class
                        
                        # 统计动作次数
                        element_counts[element_name] += 1
                        
                        # 记录文件名 (避免重复添加)
                        if filename not in element_files[element_name]:
                            element_files[element_name].append(filename)

            except json.JSONDecodeError:
                print(f"警告: 无法解析文件 '{filename}'。")
            except Exception as e:
                print(f"处理文件 '{filename}' 时发生错误: {e}")

    # 按字母顺序对元素进行排序，以确保标签分配的一致性
    sorted_unique_elements = sorted(element_to_class.keys())
    
    # 为每个唯一的元素创建离散标签
    element_to_label = {element: i for i, element in enumerate(sorted_unique_elements)}
    
    return element_to_class, element_to_label, element_counts, element_files

def print_analysis_results(element_to_class, element_to_label, element_counts, element_files):
    """以可读的格式打印分析结果。"""
    if not element_to_class or not element_to_label:
        print("没有可供分析的技术动作。")
        return

    print(f"总共找到 {len(element_to_label)} 种独特的技术动作。\n")

    # 按粗分类对结果进行分组以便更好地显示
    class_to_elements = defaultdict(list)
    for element, cls in element_to_class.items():
        label = element_to_label[element]
        count = element_counts[element]
        files = sorted(element_files[element], key=lambda f: int(os.path.splitext(f)[0])) # 按数字排序文件名
        class_to_elements[cls].append((element, label, count, files))

    # 打印分组后的结果
    for coarse_class, elements in sorted(class_to_elements.items()):
        print(f"--- 类别: {coarse_class} ---")
        # 在每个类别内按标签排序
        for element, label, count, files in sorted(elements, key=lambda x: x[1]):
            print(f"  - 动作: {element:<10} | 标签: {label} | 总数: {count}")
            # 为了简洁，只显示前几个文件名
            display_files = files[:5]
            files_str = ", ".join(display_files)
            if len(files) > 5:
                files_str += f", ... (共 {len(files)} 个文件)"
            # print(f"    所在文件: {files_str}")
        print()

if __name__ == '__main__':
    # 假设此脚本从项目根目录（/home/kang9kang/skating）运行
    # python src/utils/element.py
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    annotation_path = os.path.join(project_root, 'data', 'annotation_pured')
    
    elem_to_class, elem_to_label, elem_counts, elem_files = analyze_elements(annotation_path)
    
    if elem_to_class and elem_to_label:
        print_analysis_results(elem_to_class, elem_to_label, elem_counts, elem_files)