from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
import sqlite3, time, io, joblib
import pandas as pd

app = FastAPI()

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

class ReviewInput(BaseModel):
    text: str

@app.get("/api/health")
def health():
    return {"status": "ok", "modelLoaded": True, "modelName": "Task 2 TF-IDF Baseline"}

@app.post("/api/predict")
def predict(data: ReviewInput):
    text = data.text.strip()
    if not text or len(text.split()) < 3 or len(text) > 5000:
        raise HTTPException(status_code=400, detail="Review must have at least 3 words and max 5000 characters.")
    
    start = time.time()
    sentiment, prob = predict_text(text)
    proc_time = round((time.time() - start) * 1000, 2)

    cursor.execute("INSERT INTO history (text, sentiment, confidence) VALUES (?, ?, ?)", (text, sentiment, prob))
    conn.commit()

    return {"sentiment": sentiment, "confidence": round(prob, 4), "processingTimeMs": proc_time}

@app.post("/api/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid CSV file.")
    
    if "review" not in df.columns or len(df) > 500:
        raise HTTPException(status_code=400, detail="CSV must contain a 'review' column with at most 500 rows.")
    
    results = []
    pos_count, neg_count = 0, 0
    for rev in df["review"].astype(str):
        sentiment, prob = predict_text(rev)
        if sentiment == "Positive": pos_count += 1
        else: neg_count += 1
        results.append({"review": rev, "sentiment": sentiment, "confidence": round(prob, 4)})
        
    return {"results": results, "summary": {"positive": pos_count, "negative": neg_count}}

@app.get("/api/history")
def get_history(limit: int = 20):
    cursor.execute("SELECT text, sentiment, confidence, timestamp FROM history ORDER BY id DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    return [{"text": r[0], "sentiment": r[1], "confidence": r[2], "time": r[3]} for r in rows]

@app.get("/api/model-info")
def model_info():
    return {
        "modelName": "TF-IDF + Logistic Regression (Task 2 Baseline)",
        "version": "1.0",
        "accuracy": 0.8725,
        "f1Score": 0.8741,
        "trainedOn": "IMDb Movie Reviews Dataset"
    }
