import pandas as pd


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report
)


from joblib import dump




# ==========================================
# 1. Load Dataset
# ==========================================


print("Loading dataset...")


df = pd.read_csv("diabetes.csv")


print("Dataset loaded successfully!")
print("Shape:", df.shape)




# ==========================================
# 2. Separate Features and Target
# ==========================================


X = df.drop("Outcome", axis=1)
y = df["Outcome"]




# ==========================================
# 3. Train-Test Split
# ==========================================


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)




print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))




# ==========================================
# 4. Create Random Forest Classifier
# ==========================================


model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)




# ==========================================
# 5. Train Model
# ==========================================


print("Training model...")


model.fit(X_train, y_train)


print("Model training completed!")




# ==========================================
# 6. Evaluate Model
# ==========================================


y_pred = model.predict(X_test)


accuracy = accuracy_score(
    y_test,
    y_pred
)


print()
print("Model Accuracy:", round(accuracy, 4))


print()
print("Classification Report:")
print(classification_report(y_test, y_pred))




# ==========================================
# 7. Save Model
# ==========================================


dump(model, "model.pkl")


print()
print("Model saved successfully as model.pkl")
