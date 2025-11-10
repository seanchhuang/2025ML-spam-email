import streamlit as st
import joblib

# 載入模型與向量器
model = joblib.load("best_model.pkl")
vectorizer = joblib.load("tfidf.pkl")

st.title("垃圾郵件 / 簡訊分類系統 - Spam Classifier")

st.write("請在下方輸入一段郵件或簡訊內容，系統會判斷是否為垃圾訊息。")

text = st.text_area("輸入內容：")

if st.button("開始預測"):
    if not text.strip():
        st.warning("請先輸入內容")
    else:
        X = vectorizer.transform([text])
        pred = model.predict(X)[0]
        if pred == 1:
            st.error("🧨 判斷結果：Spam 垃圾訊息")
        else:
            st.success("✅ 判斷結果：Ham 一般訊息")
