
import pandas as pd

# Create your scam_texts.csv right in Colab
data = {
    "label": ["scam", "normal", "scam", "normal", "scam", "normal", "scam", "normal", "scam", "normal",
              "scam", "normal", "scam", "normal", "scam", "normal", "scam", "normal", "scam", "normal"],
    "text": [
        "Limited time offer! 90% OFF only today. Send advance payment now.",
        "Your order has been shipped and will arrive tomorrow.",
        "Congratulations! You won a free iPhone. Click here to claim.",
        "We have scheduled your appointment for 3 PM tomorrow.",
        "Hurry! Last chance to get 80% discount. Pay now!",
        "Thank you for your purchase. Receipt sent to your email.",
        "Instant cash loan available. No documents needed. DM now.",
        "Your subscription has been renewed successfully.",
        "Act fast! Only 2 slots left. Full payment upfront required.",
        "Your feedback is important to us. Please rate your experience.",
        "100% guarantee or money back. Send payment via UPI.",
        "Welcome to our store. Browse our latest collection.",
        "Emergency sale! Everything 70% off. Limited stock.",
        "Order confirmed. Expected delivery by Friday.",
        "No risk investment opportunity. Invest today for tomorrow.",
        "Thank you for subscribing to our newsletter.",
        "Only today! Buy 1 get 1 free. Rush order now!",
        "Payment received. Product dispatched.",
        "Double your money in 7 days. Guaranteed returns.",
        "Customer service available 24/7 for your queries."
    ]
}

df = pd.DataFrame(data)
df.to_csv("scam_texts.csv", index=False)
print("✅ Created scam_texts.csv with 20 examples")
print(df.head())
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Load dataset
df = pd.read_csv("scam_texts.csv")
print("Dataset loaded:")
print(df.head())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.3, random_state=42
)

# Convert text to numbers
vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Test model
y_pred = model.predict(X_test_vec)
print("\n✅ Model Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "trustlens_nlp_model.joblib")
joblib.dump(vectorizer, "trustlens_vectorizer.joblib")
print("\n✅ Model saved as trustlens_nlp_model.joblib")
import joblib

# Load saved model
model = joblib.load("trustlens_nlp_model.joblib")
vectorizer = joblib.load("trustlens_vectorizer.joblib")

SCAM_KEYWORDS = [
    "hurry", "limited time", "only today", "last chance",
    "90% off", "100% guarantee", "no risk", "instant cash",
    "send payment", "advance payment", "pay now"
]

def analyse_text(text):
    """
    Input: text string
    Output: dict with label, scam_probability, keywords_hit
    """
    X_vec = vectorizer.transform([text])
    proba = model.predict_proba(X_vec)[0]
    classes = model.classes_.tolist()

    scam_index = classes.index("scam")
    scam_prob = float(proba[scam_index])

    label = "scam-oriented" if scam_prob >= 0.5 else "normal"

    # Find scam keywords
    text_lower = text.lower()
    hits = [kw for kw in SCAM_KEYWORDS if kw in text_lower]

    return {
        "label": label,
        "scam_probability": round(scam_prob, 3),
        "keywords_hit": hits
    }

print("✅ NLP function ready!")
# Test scam text
scam_text = "Hurry! Limited time offer. 90% off today only. Send payment now!"
result = analyse_text(scam_text)
print("Scam test:", result)

# Test normal text
normal_text = "Your order has been confirmed. Delivery tomorrow."
result = analyse_text(normal_text)
print("Normal test:", result)

# Test Instagram-style bio
bio = "DM for orders. 100% genuine products. Advance payment required."
result = analyse_text(bio)
print("Instagram bio test:", result)
# Add more examples and re‑train
new_data = {
    "label": ["scam"] * 10 + ["normal"] * 10,
    "text": [
        "Only 2 hours left! Grab now or miss forever.",
        "Emergency discount! Everything 75% off.",
        "Huge price drop! Limited quantity, buy now.",
        "Don't miss out! Special offer ends tonight.",
        "Claim your reward! Click the link immediately.",
        "Your account is compromised. Verify credentials now.",
        "Unclaimed funds detected. Urgent action required.",
        "Investment opportunity: guaranteed 200% return.",
        "Win a luxury vacation! Enter your details here.",
        "Immediate payment required to avoid penalties."
    ] + [
        "Thank you for shopping with us.",
        "Your account has been updated successfully.",
        "Your package is out for delivery.",
        "We appreciate your feedback on our services.",
        "Meeting scheduled for tomorrow at 10 AM.",
        "Here is your monthly statement.",
        "Subscription confirmed for the next year.",
        "Your recent transaction was successful.",
        "Customer support is available 24/7.",
        "Please review our updated privacy policy."
    ]
}

new_df = pd.DataFrame(new_data)
df = pd.concat([df, new_df], ignore_index=True)
df.to_csv("scam_texts_improved.csv", index=False)

# Re‑run Cell 2 with the new CSV