import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Conv1D, GlobalMaxPooling1D, Dense, Concatenate, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def load_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return pd.DataFrame(data)

df = load_jsonl('3filtered_Amazon_Fashion_first_50k_cleaned_encoded_with_hours.jsonl')
texts = df['text'].tolist()
hours = df['hour'].values.reshape(-1, 1) / 23.0  # 归一化到[0,1]
labels = df['sentiment_encoded'].values  # 目标标签（0,1,2）

tokenizer = Tokenizer(num_words=10000)
tokenizer.fit_on_texts(texts)
X_text = tokenizer.texts_to_sequences(texts)
max_len = 100
X_text = pad_sequences(X_text, maxlen=max_len)

X_text_train, X_text_test, X_hour_train, X_hour_test, y_train, y_test = train_test_split(
    X_text, hours, labels, test_size=0.2, random_state=42
)

# 文本分支（多尺寸卷积核）
text_input = Input(shape=(max_len,), name='text_input')
embedding = Embedding(input_dim=10000, output_dim=128)(text_input)

# 并行多尺度卷积核（经典TextCNN结构）
conv_3 = Conv1D(64, 3, activation='relu', padding='valid')(embedding)
pool_3 = GlobalMaxPooling1D()(conv_3)

conv_4 = Conv1D(64, 4, activation='relu', padding='valid')(embedding)
pool_4 = GlobalMaxPooling1D()(conv_4)

conv_5 = Conv1D(64, 5, activation='relu', padding='valid')(embedding)
pool_5 = GlobalMaxPooling1D()(conv_5)

text_features = Concatenate()([pool_3, pool_4, pool_5])  # 合并多尺度特征（64*3=192维）

# 数值分支
hour_input = Input(shape=(1,), name='hour_input')

# 特征合并
merged = Concatenate()([text_features, hour_input])
merged = Dropout(0.5)(merged)  # 防止过拟合

# 分类层
dense = Dense(64, activation='relu')(merged)
output = Dense(3, activation='softmax')(dense)  # 3类输出

model = Model(inputs=[text_input, hour_input], outputs=output)
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(
    [X_text_train, X_hour_train],
    y_train,
    epochs=10,
    batch_size=64,
    validation_data=([X_text_test, X_hour_test], y_test),
    verbose=1
)

test_loss, test_acc = model.evaluate([X_text_test, X_hour_test], y_test)
print(f"\nTest Accuracy: {test_acc:.4f}")


y_pred = model.predict([X_text_test, X_hour_test]).argmax(axis=1)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['negative', 'neutral', 'positive']))


model.save('textcnn_hour_model.keras')

