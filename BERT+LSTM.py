import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np
from tqdm import tqdm


torch.manual_seed(2024)
np.random.seed(128)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#device="cpu"
print(f"{device}")



df = pd.read_json('final_filtered.jsonl', lines=True)
df=df.loc[:,["text","sentiment_encoded","hour"]]
df["hour"]=df["hour"].map(lambda x: x//2)
df.rename(columns={'sentiment_encoded': 'sentiment'},inplace=True)


train_df, test_df = train_test_split(df, test_size=0.2, random_state=624, stratify=df['sentiment'])



class TextDataset(Dataset):
    def __init__(self, texts, hours, labels, tokenizer, max_len):
        self.texts = texts
        self.hours = hours
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        hour = self.hours[idx]
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'text': text,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'hour': torch.tensor(hour, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }



class SentimentClassifier(nn.Module):
    def __init__(self, n_classes, hour_embedding_dim=8):
        super(SentimentClassifier, self).__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.hour_embedding = nn.Embedding(12, hour_embedding_dim)

        self.lstm = nn.LSTM(
            input_size=768,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 * 2 + hour_embedding_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes)
        )

    def forward(self, input_ids, attention_mask, hour):
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        sequence_output = bert_output.last_hidden_state

        lstm_output, (hidden, cell) = self.lstm(sequence_output)
        lstm_last_output = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)

        hour_embedded = self.hour_embedding(hour)
        combined = torch.cat((lstm_last_output, hour_embedded), dim=1)

        return self.classifier(combined)



def train_epoch(model, data_loader, loss_fn, optimizer, device, n_examples):
    model = model.train()
    losses = []
    correct_predictions = 0

    for d in tqdm(data_loader, desc="Training"):
        input_ids = d["input_ids"].to(device)
        attention_mask = d["attention_mask"].to(device)
        hours = d["hour"].to(device)
        labels = d["label"].to(device)

        outputs = model(input_ids, attention_mask, hours)
        _, preds = torch.max(outputs, dim=1)
        loss = loss_fn(outputs, labels)

        correct_predictions += torch.sum(preds == labels)
        losses.append(loss.item())

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    return np.mean(losses), correct_predictions.double() / n_examples


def eval_model(model, data_loader, loss_fn, device, n_examples):
    model = model.eval()
    losses = []
    correct_predictions = 0

    with torch.no_grad():
        for d in tqdm(data_loader, desc="Evaluating"):
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            hours = d["hour"].to(device)
            labels = d["label"].to(device)

            outputs = model(input_ids, attention_mask, hours)
            _, preds = torch.max(outputs, dim=1)
            loss = loss_fn(outputs, labels)

            correct_predictions += torch.sum(preds == labels)
            losses.append(loss.item())

    return np.mean(losses), correct_predictions.double() / n_examples


if __name__ == '__main__':
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    MAX_LEN = 128
    BATCH_SIZE = 32
    EPOCHS = 20

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=623, stratify=df['sentiment'])


    def create_data_loader(df, tokenizer, max_len, batch_size):
        ds = TextDataset(
            texts=df.text.values,
            hours=df.hour.values,
            labels=df.sentiment.values,
            tokenizer=tokenizer,
            max_len=max_len
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)  # Windows上num_workers设为0


    train_data_loader = create_data_loader(train_df, tokenizer, MAX_LEN, BATCH_SIZE)
    test_data_loader = create_data_loader(test_df, tokenizer, MAX_LEN, BATCH_SIZE)

    model = SentimentClassifier(n_classes=3).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    loss_fn = nn.CrossEntropyLoss().to(device)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_accuracy = 0

    for epoch in range(EPOCHS):
        print(f'Epoch {epoch + 1}/{EPOCHS}')
        print('-' * 10)

        train_loss, train_acc = train_epoch(
            model, train_data_loader, loss_fn, optimizer, device, len(train_df))
        print(f'Train loss {train_loss:.4f}, accuracy {train_acc:.4f}')

        val_loss, val_acc = eval_model(
            model, test_data_loader, loss_fn, device, len(test_df))
        print(f'Validation loss {val_loss:.4f}, accuracy {val_acc:.4f}\n')

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc.cpu().numpy())
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc.cpu().numpy())

        if val_acc > best_accuracy:
            torch.save(model.state_dict(), 'best_model_state.bin')
        best_accuracy = val_acc

        print("Final evaluation on test set:")
        model.load_state_dict(torch.load('best_model_state.bin'))
        test_loss, test_acc = eval_model(model, test_data_loader, loss_fn, device, len(test_df))
        print(f'Test accuracy: {test_acc:.4f}')


        model_save_path = "sentiment_model.pth"

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss_fn,
            'train_acc': train_acc,
            'val_acc': val_acc,
        }, model_save_path)

        print(f"Successfully saved to {model_save_path}")