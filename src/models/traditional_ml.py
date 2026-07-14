import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import time

def load_data(train_path, test_path):
    print("Loading data...")
    train_df = pd.read_csv(train_path, sep=';', on_bad_lines='skip')
    test_df = pd.read_csv(test_path, sep=';', on_bad_lines='skip')
    
    # Ensure no missing values
    train_df = train_df.dropna(subset=['vietnamese_text', 'label'])
    test_df = test_df.dropna(subset=['vietnamese_text', 'label'])
    
    X_train = train_df['vietnamese_text'].astype(str).tolist()
    y_train = train_df['label'].astype(int).tolist()
    
    X_test = test_df['vietnamese_text'].astype(str).tolist()
    y_test = test_df['label'].astype(int).tolist()
    
    return X_train, y_train, X_test, y_test

def main():
    TRAIN_PATH = '../../data/processed/train_final.csv'
    TEST_PATH = '../../data/processed/test_final.csv'
    
    X_train, y_train, X_test, y_test = load_data(TRAIN_PATH, TEST_PATH)
    
    print("Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=10000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Decision Tree": DecisionTreeClassifier(),
        "Support Vector Machine (SVM)": SVC(kernel='linear')
    }
    
    print("\n" + "="*50)
    print("TRADITIONAL MACHINE LEARNING PERFORMANCE")
    print("="*50)
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        start_time = time.time()
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        duration = time.time() - start_time
        
        acc = accuracy_score(y_test, y_pred)
        print(f"✅ {name} Accuracy: {acc:.4f} (Time: {duration:.2f}s)")
        print(classification_report(y_test, y_pred, target_names=["Real (0)", "Fake (1)"]))

if __name__ == "__main__":
    main()
