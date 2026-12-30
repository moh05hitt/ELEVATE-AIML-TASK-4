import streamlit as st
import pandas as pd
import plotly.express as px
import joblib, sqlite3, time

loaded = joblib.load("baseline.pkl")
if isinstance(loaded, tuple):
    a, b = loaded[0], loaded[1]
    vectorizer, model = (a, b) if hasattr(a, "transform") else (b, a)
else:
    vectorizer, model = None, loaded

def predict_text(txt):
    if vectorizer is not None:
        vec = vectorizer.transform([txt])
        pred = model.predict(vec)[0]
        prob = float(max(model.predict_proba(vec)[0])) if hasattr(model, "predict_proba") else 0.90
    else:
        pred = model.predict([txt])[0]
        prob = float(max(model.predict_proba([txt])[0])) if hasattr(model, "predict_proba") else 0.90
    sentiment = "Positive" if pred == 1 or str(pred).lower() == "positive" else "Negative"
    return sentiment, prob

conn = sqlite3.connect("predictions.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        text TEXT,
        sentiment TEXT,
        confidence REAL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
""")
conn.commit()

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Analyze Page", "Batch Page", "History Page", "About Page"])

if page == "Analyze Page":
    st.title("🎬 Movie Review Sentiment Analyzer")
    review = st.text_area("Enter a movie review:")
    if st.button("Analyze"):
        text = review.strip()
        if not text or len(text.split()) < 3 or len(text) > 5000:
            st.error("Review must have at least 3 words and max 5000 characters.")
        else:
            start = time.time()
            sentiment, prob = predict_text(text)
            proc_time = round((time.time() - start) * 1000, 2)

            cursor.execute("INSERT INTO history (text, sentiment, confidence) VALUES (?, ?, ?)", (text, sentiment, prob))
            conn.commit()

            color = "green" if sentiment == "Positive" else "red"
            st.markdown(f"### Sentiment: :{color}[{sentiment}]")
            st.progress(prob)
            st.write(f"Confidence: {prob*100:.1f}% | Processing Time: {proc_time} ms")

elif page == "Batch Page":
    st.title("📂 Batch Review Analysis")
    uploaded = st.file_uploader("Upload CSV (must contain a 'review' column, max 500 rows)", type=["csv"])
    if uploaded and st.button("Process CSV"):
        df = pd.read_csv(uploaded)
        if "review" not in df.columns or len(df) > 500:
            st.error("CSV must contain a 'review' column with at most 500 rows.")
        else:
            results = []
            pos_count, neg_count = 0, 0
            for rev in df["review"].astype(str):
                sentiment, prob = predict_text(rev)
                if sentiment == "Positive": pos_count += 1
                else: neg_count += 1
                results.append({"review": rev, "sentiment": sentiment, "confidence": round(prob, 4)})
            
            df_res = pd.DataFrame(results)
            st.dataframe(df_res)
            fig = px.pie(names=["Positive", "Negative"], values=[pos_count, neg_count], title="Sentiment Distribution")
            st.plotly_chart(fig)
            st.download_button("Download Results CSV", df_res.to_csv(index=False), "predictions.csv", "text/csv")

elif page == "History Page":
    st.title("🕒 Recent Prediction History")
    cursor.execute("SELECT text, sentiment, confidence, timestamp FROM history ORDER BY id DESC LIMIT 20")
    rows = cursor.fetchall()
    st.table(pd.DataFrame(rows, columns=["Text", "Sentiment", "Confidence", "Timestamp"]))

elif page == "About Page":
    st.title("ℹ️ About the Model")
    st.json({
        "modelName": "TF-IDF + Logistic Regression (Task 2 Baseline)",
        "version": "1.0",
        "accuracy": 0.8725,
        "f1Score": 0.8741,
        "trainedOn": "IMDb Movie Reviews Dataset"
    })
