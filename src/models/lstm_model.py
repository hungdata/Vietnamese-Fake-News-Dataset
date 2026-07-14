import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, SpatialDropout1D
from sklearn.metrics import accuracy_score, classification_report
import time

MAX_NB_WORDS = 50000
MAX_SEQUENCE_LENGTH = 250
EMBEDDING_DIM = 100

def load_data(train_path, test_path):
    print("Loading data...")
    train_df = pd.read_csv(train_path, sep=';', on_bad_lines='skip')
    test_df = pd.read_csv(test_path, sep=';', on_bad_lines='skip')
    
    train_df = train_df.dropna(subset=['vietnamese_text', 'label'])
    test_df = test_df.dropna(subset=['vietnamese_text', 'label'])
    
    X_train = train_df['vietnamese_text'].astype(str).values
    y_train = train_df['label'].astype(int).values
    
    X_test = test_df['vietnamese_text'].astype(str).values
    y_test = test_df['label'].astype(int).values
    
    return X_train, y_train, X_test, y_test

def build_model(vocab_size):
    model = Sequential()
    model.add(Embedding(vocab_size, EMBEDDING_DIM, input_length=MAX_SEQUENCE_LENGTH))
    model.add(SpatialDropout1D(0.2))
    model.add(LSTM(100, dropout=0.2, recurrent_dropout=0.2))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def main():
    TRAIN_PATH = '../../data/processed/train_final.csv'
    TEST_PATH = '../../data/processed/test_final.csv'
    
    X_train, y_train, X_test, y_test = load_data(TRAIN_PATH, TEST_PATH)
    
    print("Tokenizing text...")
    tokenizer = Tokenizer(num_words=MAX_NB_WORDS, filters='!"#$%&()*+,-./:;<=>?@[\]^_`{|}~', lower=True)
    tokenizer.fit_on_texts(X_train)
    
    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_test_seq = tokenizer.texts_to_sequences(X_test)
    
    X_train_padded = pad_sequences(X_train_seq, maxlen=MAX_SEQUENCE_LENGTH)
    X_test_padded = pad_sequences(X_test_seq, maxlen=MAX_SEQUENCE_LENGTH)
    
    vocab_size = min(MAX_NB_WORDS, len(tokenizer.word_index) + 1)
    
    print("Building LSTM model...")
    model = build_model(vocab_size)
    model.summary()
    
    print("\nTraining LSTM...")
    epochs = 5
    batch_size = 64
    
    start_time = time.time()
    history = model.fit(X_train_padded, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.1, verbose=1)
    
    print("\nEvaluating LSTM...")
    y_pred_prob = model.predict(X_test_padded)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    acc = accuracy_score(y_test, y_pred)
    duration = time.time() - start_time
    print(f"\n✅ LSTM Accuracy: {acc:.4f} (Time: {duration:.2f}s)")
    print(classification_report(y_test, y_pred, target_names=["Real (0)", "Fake (1)"]))

if __name__ == "__main__":
    main()
