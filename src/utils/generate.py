import os
import json
import copy

def filter_and_save_elements(source_dir, target_dir):
    """
    筛选 JSON 文件中 jump_comb 为 0 的技术动作，并保存到新目录。

    参数:
        source_dir (str): 包含原始标注 JSON 文件的目录。
        target_dir (str): 用于保存处理后 JSON 文件的目录。
    """
    # 1. 确保源目录存在
    if not os.path.isdir(source_dir):
        print(f"错误: 源目录 '{source_dir}' 不存在。")
        return

    # 2. 创建目标目录（如果尚不存在）
    os.makedirs(target_dir, exist_ok=True)
    print(f"将把处理后的文件保存到: '{target_dir}'")

    # 3. 遍历源目录中的所有 JSON 文件
    json_files = [f for f in os.listdir(source_dir) if f.endswith('.json')]
    if not json_files:
        print(f"警告: 在 '{source_dir}' 中没有找到 JSON 文件。")
        return

    processed_count = 0
    for filename in json_files:
        source_path = os.path.join(source_dir, filename)
        target_path = os.path.join(target_dir, filename)

        try:
            with open(source_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 创建原始数据的深拷贝以进行修改
            new_data = copy.deepcopy(data)
            
            # 筛选 executed_element
            original_elements = data.get("executed_element", {})
            filtered_elements = {}
            
            for key, details in original_elements.items():
                # 检查 jump_comb 是否为 0
                if details.get("jump_comb") == 0:
                    filtered_elements[key] = details
            
            # 用筛选后的结果替换原始字典
            new_data["executed_element"] = filtered_elements

            # 4. 将修改后的数据写入新文件
            with open(target_path, 'w', encoding='utf-8') as f:
                json.dump(new_data, f, indent=4, ensure_ascii=False)
            
            processed_count += 1

        except json.JSONDecodeError:
            print(f"警告: 无法解析文件 '{filename}'，已跳过。")
        except Exception as e:
            print(f"处理文件 '{filename}' 时发生错误: {e}，已跳过。")

    print(f"\n处理完成。共处理并保存了 {processed_count} 个文件。")


if __name__ == '__main__':
    # 假设此脚本位于 src/utils/ 目录中
    # 向上两级找到项目根目录 /home/kang9kang/skating/
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # 定义源目录和目标目录
    source_annotation_dir = os.path.join(project_root, 'data', 'annotation')
    target_annotation_dir = os.path.join(project_root, 'data', 'annotation_pured')
    
    # 执行筛选和保存操作
    filter_and_save_elements(source_annotation_dir, target_annotation_dir)
