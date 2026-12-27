import csv
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

st.title("Filter SMS Spam dengan Naive Bayes")


@st.cache_resource
def train():
    df = pd.read_csv("sms.tsv", sep="\t", header=None, names=["label", "text"], quoting=csv.QUOTE_NONE)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    y = (df["label"] == "spam").astype(int).values
    X_tr, X_te, y_tr, y_te = train_test_split(df["text"], y, test_size=0.2, random_state=42, stratify=y)
    vec = CountVectorizer(lowercase=True)
    model = MultinomialNB(alpha=1.0).fit(vec.fit_transform(X_tr), y_tr)
    return vec, model, model.score(vec.transform(X_te), y_te)


vec, model, acc = train()
st.caption(f"Multinomial Naive Bayes (alpha = 1), akurasi data uji {acc:.1%}. Aplikasi untuk tugas kuliah.")

text = st.text_area("Tulis isi SMS", "WINNER! You have been selected to claim a FREE prize. Call 09061234567 now.")
if st.button("Periksa") and text.strip():
    X = vec.transform([text])
    p_spam = model.predict_proba(X)[0, 1]
    msg = f"Peluang spam: {p_spam:.1%}"
    (st.error if p_spam > 0.5 else st.success)(("SPAM. " if p_spam > 0.5 else "BUKAN SPAM (ham). ") + msg)
    ratio = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    idx = X.nonzero()[1]
    if len(idx):
        words = np.array(vec.get_feature_names_out())[idx]
        st.write("Kata yang dikenali dan kecenderungannya (positif = condong spam):")
        st.dataframe(pd.DataFrame({"kata": words, "log-rasio": ratio[idx].round(2)})
                     .sort_values("log-rasio", ascending=False), hide_index=True)
    else:
        st.info("Tidak ada kata yang dikenali model, sehingga keputusan hanya bergantung pada peluang awal kelas.")
