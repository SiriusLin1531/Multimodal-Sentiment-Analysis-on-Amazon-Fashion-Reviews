import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Input, Dense, concatenate
from tensorflow.keras.models import Model
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.regularizers import l2

# 加载数据集
df = pd.read_json('filtered_data_with_sentiment_encoded.jsonl', lines=True)

# 假设 'image_features' 是从 ResNet50 提取的特征，'sentiment_encoded' 是情感标签
X_image_features = np.array(df['image_features'].tolist()).astype(np.float32)

# 将情感标签转换为one-hot编码
num_classes = df['sentiment_encoded'].nunique()
y = to_categorical(df['sentiment_encoded'], num_classes=num_classes)

# 初始化 TF-IDF 向量化器
vectorizer = TfidfVectorizer(max_features=5000)
X_text_raw = df['text'].values

# 转换文本数据为 TF-IDF 特征
X_text_tfidf = vectorizer.fit_transform(X_text_raw).toarray()

# 定义模型输入层，并为每个输入层指定名称
text_input = Input(shape=(X_text_tfidf.shape[1],), name='text_input')
image_input = Input(shape=(X_image_features.shape[1],), name='image_input')

# 文本处理部分：使用全连接层
text_dense = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(text_input)
text_dense = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(text_dense)

# 图像处理部分：使用全连接层
image_dense = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(image_input)
image_dense = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(image_dense)

# 合并文本和图像特征
merged_vector = concatenate([text_dense, image_dense])

# 输出层
output_layer = Dense(num_classes, activation='softmax')(merged_vector)

# 构建完整模型
model = Model(inputs={'text_input': text_input, 'image_input': image_input}, outputs=output_layer)

# 编译模型
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 交叉验证
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_no = 1
total_loss = 0
total_accuracy = 0

for train_index, val_index in skf.split(X_text_tfidf, np.argmax(y, axis=1)):
    print(f'Fold {fold_no}...')
    X_text_train, X_text_val = X_text_tfidf[train_index], X_text_tfidf[val_index]
    X_image_train, X_image_val = X_image_features[train_index], X_image_features[val_index]
    y_train, y_val = y[train_index], y[val_index]
    
    # 训练模型时使用字典形式传递输入数据
    model.fit({'text_input': X_text_train, 'image_input': X_image_train}, y_train, epochs=10, batch_size=32,
              validation_data=({'text_input': X_text_val, 'image_input': X_image_val}, y_val))
    
    # 评估模型
    loss, accuracy = model.evaluate({'text_input': X_text_val, 'image_input': X_image_val}, y_val)
    print(f"Fold {fold_no} Test loss: {loss}, Test accuracy: {accuracy}")
    total_loss += loss
    total_accuracy += accuracy
    fold_no += 1

# 计算平均损失和准确率
average_loss = total_loss / fold_no
average_accuracy = total_accuracy / fold_no
print(f"Average Test loss: {average_loss}, Average Test accuracy: {average_accuracy}")