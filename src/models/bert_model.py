import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AdamW, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, classification_report
import time

MODEL_NAME = 'vinai/phobert-base'
MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 3
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]
        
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
            'labels': torch.tensor(label, dtype=torch.long)
        }

def load_data(train_path, test_path):
    print("Loading data...")
    train_df = pd.read_csv(train_path, sep=';', on_bad_lines='skip')
    test_df = pd.read_csv(test_path, sep=';', on_bad_lines='skip')
    
    train_df = train_df.dropna(subset=['vietnamese_text', 'label'])
    test_df = test_df.dropna(subset=['vietnamese_text', 'label'])
    
    return train_df, test_df

def train_epoch(model, data_loader, optimizer, device, scheduler):
    model = model.train()
    losses = []
    correct_predictions = 0
    
    for d in data_loader:
        input_ids = d["input_ids"].to(device)
        attention_mask = d["attention_mask"].to(device)
        labels = d["labels"].to(device)
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        logits = outputs.logits
        
        _, preds = torch.max(logits, dim=1)
        correct_predictions += torch.sum(preds == labels)
        losses.append(loss.item())
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
    return correct_predictions.double() / len(data_loader.dataset), np.mean(losses)

def eval_model(model, data_loader, device):
    model = model.eval()
    losses = []
    correct_predictions = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for d in data_loader:
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            labels = d["labels"].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            logits = outputs.logits
            
            _, preds = torch.max(logits, dim=1)
            correct_predictions += torch.sum(preds == labels)
            losses.append(loss.item())
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    return correct_predictions.double() / len(data_loader.dataset), np.mean(losses), all_preds, all_labels

def main():
    TRAIN_PATH = '../../data/processed/train_final.csv'
    TEST_PATH = '../../data/processed/test_final.csv'
    
    train_df, test_df = load_data(TRAIN_PATH, TEST_PATH)
    
    print(f"Loading tokenizer {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    train_dataset = FakeNewsDataset(train_df['vietnamese_text'].values, train_df['label'].values, tokenizer, MAX_LEN)
    test_dataset = FakeNewsDataset(test_df['vietnamese_text'].values, test_df['label'].values, tokenizer, MAX_LEN)
    
    train_data_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_data_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Loading model {MODEL_NAME} to {device}...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model = model.to(device)
    
    optimizer = AdamW(model.parameters(), lr=2e-5, correct_bias=False)
    total_steps = len(train_data_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print('-' * 10)
        
        train_acc, train_loss = train_epoch(model, train_data_loader, optimizer, device, scheduler)
        print(f"Train loss {train_loss:.4f} accuracy {train_acc:.4f}")
        
    print("\nEvaluating PhoBERT...")
    test_acc, test_loss, y_pred, y_test = eval_model(model, test_data_loader, device)
    
    duration = time.time() - start_time
    print(f"\n✅ PhoBERT Accuracy: {test_acc:.4f} (Time: {duration:.2f}s)")
    print(classification_report(y_test, y_pred, target_names=["Real (0)", "Fake (1)"]))

if __name__ == "__main__":
    main()
