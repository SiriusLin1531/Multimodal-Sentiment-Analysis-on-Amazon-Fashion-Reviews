import json
import re

def clean_html(text):
    # 移除HTML标签
    clean = re.compile('<.*?>')
    return re.sub(clean, '', text)

def remove_br(text):
    # 移除换行标签 <br> 和 <br/>
    return re.sub(r'<br\s*/?>', '', text)

# 读取JSONL数据集
data_list = []
with open('filtered_data_cleaned.json', 'r') as file:
    for line in file:
        # 将每行解析为JSON对象
        data = json.loads(line)
        # 应用清洗函数到 'text' 字段
        if 'text' in data:
            data['text'] = clean_html(data['text'])
            data['text'] = remove_br(data['text'])
        data_list.append(data)

# 将处理后的数据保存为新的JSONL文件
with open('filtered_data_cleaned_no_br.json', 'w') as outfile:
    for data in data_list:
        # 将每个清洗后的数据项转换为JSON字符串，并写入文件
        json.dump(data, outfile)
        outfile.write('\n')  # 在每个 JSON 对象后添加换行符