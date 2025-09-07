from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
from pathlib import Path
import datetime
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from src.preprocessing import clean_text

app = Flask(__name__)

# ---------------- PATHS ---------------- #
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "restaurant_reviews.csv"
RESTAURANTS_PATH = BASE_DIR / "data" / "restaurants.csv"
MODEL_PATH = BASE_DIR / "models" / "svm.pkl"
VECT_PATH = BASE_DIR / "models" / "vect.pkl"

# ---------------- GLOBALS ---------------- #
df = pd.DataFrame()
restaurants_df = pd.DataFrame()
model = None
vectorizer = None

# ---------------- LOAD REVIEWS ---------------- #
def load_data():
    global df
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.DataFrame(columns=["Restaurant","Review","Rating","Sentiment","Cleaned","Timestamp"])

    # Create sentiment column if missing (1 = positive, 0 = negative)
    if "Sentiment" not in df.columns:
        df["Sentiment"] = df["Rating"].apply(lambda x: 1 if x >= 3 else 0)

    # Clean text
    df["Cleaned"] = df["Review"].apply(clean_text)

    # Add timestamp if missing
    if "Timestamp" not in df.columns:
        df["Timestamp"] = pd.Timestamp.now()

# ---------------- LOAD RESTAURANTS ---------------- #
def load_restaurants():
    global restaurants_df
    if RESTAURANTS_PATH.exists():
        restaurants_df = pd.read_csv(RESTAURANTS_PATH)
    else:
        restaurants_df = pd.DataFrame(columns=["Restaurants", "Descriptions", "Images"])

# ---------------- TRAIN OR LOAD MODEL ---------------- #
def train_or_load():
    global model, vectorizer
    if MODEL_PATH.exists() and VECT_PATH.exists():
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECT_PATH)
        print("Model and vectorizer loaded from disk.")
    else:
        # Train new model
        X, y = df["Cleaned"], df["Sentiment"]
        vectorizer = TfidfVectorizer(max_features=5000)
        X_vec = vectorizer.fit_transform(X)
        Xtr, Xte, ytr, yte = train_test_split(X_vec, y, test_size=0.2, random_state=42)
        model = SVC(kernel="linear", probability=True)
        model.fit(Xtr, ytr)
        print("Initial training accuracy:", accuracy_score(yte, model.predict(Xte)))

        # Save trained model and vectorizer
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(vectorizer, VECT_PATH)

# ---------------- GET RESTAURANT STATS ---------------- #
def restaurant_stats(name):
    subset = df[df["Restaurant"].str.lower() == name.lower()]
    desc = "No description available"
    img = "/static/images/default.jpg"

    # Get restaurant info
    if not restaurants_df.empty:
        match = restaurants_df[restaurants_df["Restaurants"].str.lower() == name.lower()]
        if not match.empty:
            desc = match["Descriptions"].values[0]
            if "Images" in match.columns and pd.notna(match["Images"].values[0]):
                img = match["Images"].values[0]

    pos = int((subset["Sentiment"] == 1).sum())
    neg = int((subset["Sentiment"] == 0).sum())
    avg = float(subset["Rating"].mean()) if not subset.empty else 0

    reviews_list = [
        {
            "text": r,
            "sentiment": "Positive" if s==1 else "Negative",
            "rating": rat,
            "timestamp": str(t)
        }
        for r, s, rat, t in zip(subset["Review"], subset["Sentiment"], subset["Rating"], subset["Timestamp"])
    ]

    return {
        "name": name,
        "description": desc,
        "image": img,
        "pos_count": pos,
        "neg_count": neg,
        "avg_rating": round(avg, 1),
        "total_reviews": len(subset),
        "reviews": reviews_list
    }

# ---------------- ROUTES ---------------- #
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/restaurant.html")
def restaurant_page():
    return render_template("restaurant.html")

@app.route("/api/restaurant/<name>")
def api_restaurant(name):
    stats = restaurant_stats(name)
    return jsonify(stats)

@app.route("/api/review/<name>", methods=["POST"])
def api_review(name):
    global df, model, vectorizer
    data = request.get_json()
    review = data.get("review","").strip()
    rating = data.get("rating", 3)

    if not review:
        return jsonify({"error":"Review text cannot be empty"}), 400

    try:
        rating = int(rating)
        if rating < 1 or rating > 5:
            raise ValueError()
    except:
        return jsonify({"error":"Rating must be an integer between 1 and 5"}), 400

    # Preprocess and predict sentiment
    cleaned = clean_text(review)
    X_vec = vectorizer.transform([cleaned])
    pred = int(model.predict(X_vec)[0])
    sentiment_str = "Positive" if pred==1 else "Negative"

    # Save new review
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_row = {
        "Restaurant": name,
        "Review": review,
        "Rating": rating,
        "Sentiment": pred,
        "Cleaned": cleaned,
        "Timestamp": timestamp
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(DATA_PATH, index=False)

    stats = restaurant_stats(name)
    return jsonify({"last_sentiment": sentiment_str, **stats})

# ---------------- MAIN ---------------- #
if __name__ == "__main__":
    load_data()
    load_restaurants()
    train_or_load()
    app.run(debug=True)
