import joblib

# 載入已訓練好的模型與向量器
model = joblib.load("best_model.pkl")
vectorizer = joblib.load("tfidf.pkl")

def predict_text(text: str) -> str:
    X = vectorizer.transform([text])
    pred = model.predict(X)[0]
    return "Spam" if pred == 1 else "Ham"


if __name__ == "__main__":
    print("=== Spam Email / SMS Detector (CLI) ===")
    print("輸入 q 離開程式")

    while True:
        msg = input("\n請輸入郵件或簡訊內容：\n")
        if msg.strip().lower() == "q":
            print("離開程式，再見～")
            break
        result = predict_text(msg)
        print("判斷結果：", "🧨 Spam 垃圾訊息" if result == "Spam" else "✅ Ham 一般訊息")

