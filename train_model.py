import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


def main():
    # 1. 讀取資料
    df = pd.read_csv("sms_spam_no_header.csv", header=None, names=["label", "text"], encoding="latin-1")
    print(f"資料筆數：{len(df)}")

    # 2. Label 編碼
    le = LabelEncoder()
    y = le.fit_transform(df["label"])  # ham=0, spam=1

    # 3. TF-IDF 特徵轉換
    tfidf = TfidfVectorizer(stop_words="english", max_features=3000)
    X = tfidf.fit_transform(df["text"].astype(str))

    # 4. 切分訓練 / 測試資料
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 5. 多模型比較
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": LinearSVC(),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    results = []
    best_model = None
    best_name = ""
    best_f1 = 0

    for name, model in models.items():
        print(f"\n===== 訓練模型：{name} =====")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        pre = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results.append([name, acc, pre, rec, f1])
        print(f"Accuracy: {acc:.4f}, Precision: {pre:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name

    # 6. 顯示結果表格
    results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1"])
    print("\n=== 模型比較結果 ===")
    print(results_df)

    # 7. 混淆矩陣
    print(f"\n最佳模型：{best_name}, F1 = {best_f1:.4f}")
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.close()
    print("已輸出混淆矩陣圖：confusion_matrix.png")

    # 8. ROC Curve
    try:
        if hasattr(best_model, "decision_function"):
            y_score = best_model.decision_function(X_test)
        else:
            y_score = best_model.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_auc = auc(fpr, tpr)

        plt.figure()
        plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")
        plt.title(f"ROC Curve - {best_name}")
        plt.tight_layout()
        plt.savefig("roc_curve.png")
        plt.close()
        print("已輸出 ROC 圖：roc_curve.png")
    except Exception as e:
        print("畫 ROC 時發生錯誤（模型不支援）：", e)

    # 9. 儲存模型與向量器
    joblib.dump(best_model, "best_model.pkl")
    joblib.dump(tfidf, "tfidf.pkl")
    print("已儲存最佳模型：best_model.pkl 以及向量器：tfidf.pkl")


if __name__ == "__main__":
    main()
