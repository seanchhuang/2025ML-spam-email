print("=== 開始跑 data_eda.py ===")

import pandas as pd
import matplotlib.pyplot as plt

# 讀取沒有欄位名稱的 CSV，指定兩欄：label, text
df = pd.read_csv("sms_spam_no_header.csv", header=None, names=["label", "text"], encoding="latin-1")

print("前 5 筆資料：")
print(df.head())
print("\n資料資訊：")
print(df.info())
print("\n類別分布：")
print(df["label"].value_counts())
print("\n類別比例：")
print(df["label"].value_counts(normalize=True))

# 加一個文字長度欄位
df["text_length"] = df["text"].astype(str).str.len()
print("\n文字長度統計：")
print(df["text_length"].describe())

# 畫字數分布直方圖
plt.hist(df["text_length"], bins=50)
plt.title("Text Length Distribution")
plt.xlabel("Length")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("text_length_hist.png")
plt.close()
print("已輸出文字長度直方圖：text_length_hist.png")
