import json

# 定义输入和输出文件名
input_filename = 'Amazon_Fashion.jsonl'
output_filename = 'filtered_Amazon_Fashion.jsonl'

# 打开输入文件和输出文件
with open(input_filename, 'r', encoding='utf-8') as infile, open(output_filename, 'w', encoding='utf-8') as outfile:
    # 逐行读取输入文件
    for line in infile:
        # 将每行的JSON字符串转换为字典
        data = json.loads(line)

        # 检查是否包含图片和verified_purchase为true
        if 'images' in data and data['verified_purchase'] and data['images']:
            # 检查是否有小图片的URL
            if len(data['images']) > 0 and 'small_image_url' in data['images'][0]:
                # 提取需要的信息
                filtered_data = {
                    'rating': data['rating'],
                    'text': data['text'],
                    'images': data['images'][0]['small_image_url']  # 只保留小图片的URL
                }

                # 将提取的数据转换回JSON字符串，并写入输出文件
                json.dump(filtered_data, outfile)
                outfile.write('\n')  # 每个JSON对象后添加换行符

print(f"Filtered data has been saved to {output_filename}")