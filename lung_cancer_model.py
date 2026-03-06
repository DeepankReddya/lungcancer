# lung_cancer_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load dataset
data = pd.read_csv("lungcancer.csv")

# 2. Encode categorical columns
le = LabelEncoder()

data["GENDER"] = le.fit_transform(data["GENDER"])
data["LUNG_CANCER"] = le.fit_transform(data["LUNG_CANCER"])

# 3. Define features and target
X = data.drop("LUNG_CANCER", axis=1)
y = data["LUNG_CANCER"]

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 6. Prediction
y_pred = model.predict(X_test)

# 7. Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)