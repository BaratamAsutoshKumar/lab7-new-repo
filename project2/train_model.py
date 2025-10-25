# train_model.py
# -----------------------------
# Train a simple RandomForest model on the Iris dataset
# and save it as model.pkl
# -----------------------------

import pickle
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Load the dataset
iris = load_iris()
X, y = iris.data, iris.target

# 2. Split into train and test sets (optional, for evaluation)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate accuracy
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Model accuracy on test set: {acc:.4f}")

# 5. Save the trained model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved successfully as 'model.pkl'")
