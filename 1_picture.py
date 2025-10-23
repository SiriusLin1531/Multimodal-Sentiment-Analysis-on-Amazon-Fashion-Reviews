import json
import requests
from PIL import Image
from io import BytesIO
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
import numpy as np

# 加载预训练的ResNet50模型，使用 ImageNet 预训练权重
model = ResNet50(weights='imagenet', include_top=False, pooling='avg')

def download_image(url, index, total_images):
    try:
        response = requests.get(url)
        if response.status_code == 200:
            return Image.open(BytesIO(response.content))
        else:
            print(f"Failed to download image from {url}")
            return None
    except Exception as e:
        print(f"Error downloading image from {url}: {e}")
        return None

def extract_image_features(image):
    # 确保图像是RGB格式
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # 调整大小以匹配ResNet50的输入要求
    img_array = img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # 使用ResNet50模型提取特征
    features = model.predict(img_array)
    return features

def process_comment(comment):
    # 下载并提取每张图片的特征
    image_features_list = []
    total_images = len(comment['small_image_urls'])
    for index, url in enumerate(comment['small_image_urls']):
        image = download_image(url, index, total_images)
        if image:
            features = extract_image_features(image)
            image_features_list.append(features)
    # 如果有多张图片，可以取平均特征，或者根据需要进行其他处理
    if image_features_list:
        avg_features = np.mean(image_features_list, axis=0)
        return avg_features.flatten().tolist()  # 转换为列表并返回一个扁平化的特征向量
    else:
        return np.zeros(model.output_shape[1]).tolist()  # 返回一个全零向量作为默认特征，并转换为列表

# 读取 JSONL 文件并处理每个评论
data_list = []
comment_index = 0
total_comments = sum(1 for line in open('filtered_data_ascii01.json'))  # 估算总评论数
with open('filtered_data_ascii01.json', 'r') as file:
    for line in file:
        comment_index += 1
        data = json.loads(line)
        if 'small_image_urls' in data:
            data['image_features'] = process_comment(data)
            data_list.append(data)
            # print(f"Processed comment {comment_index}/{total_comments}")  # 每处理完一条评论输出

# 将处理后的数据保存为新的 JSONL 文件
with open('filtered_data_with_features.json', 'w') as outfile:
    for data in data_list:
        # 将每个清洗后的数据项转换为 JSON 字符串，并写入文件
        json.dump(data, outfile)
        outfile.write('\n')  # 在每个 JSON 对象后添加换行符