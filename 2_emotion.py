import pandas as pd
from sklearn.preprocessing import LabelEncoder
import json

# 读取JSONL文件并创建DataFrame
def read_jsonl(file_path):
    data = []
    with open(file_path, 'r') as file:
        for line in file:
            data.append(json.loads(line))
    return pd.DataFrame(data)

# 将DataFrame转换为JSONL格式
def write_jsonl(data, file_path):
    with open(file_path, 'w') as f:
        for index, row in data.iterrows():
            json.dump(row.to_dict(), f)
            f.write('\n')  # 在每个JSON对象后添加换行符

# 定义一个函数，根据评分返回情感标签
def get_sentiment(rating):
    if rating > 3:
        return 'positive'
    elif 2 <= rating <= 3:
        return 'neutral'
    else:
        return 'negative'

# 读取JSONL文件并创建DataFrame
filtered_data = read_jsonl('filtered_data_with_features.json')

# 应用函数，创建新的情感标签列
filtered_data['sentiment'] = filtered_data['rating'].apply(get_sentiment)

# 将文本标签转换为数值标签
# 首先需要将标签映射到对应的数值
sentiment_mapping = {'negative': 0, 'neutral': 1, 'positive': 2}
filtered_data['sentiment_encoded'] = filtered_data['sentiment'].map(sentiment_mapping)

# 将处理后的数据转换回JSONL格式并保存
write_jsonl(filtered_data, 'filtered_data_with_sentiment_encoded.jsonl')