import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Loading dataset using NumPy...")

# Loading CSV using NumPy (allow strings)
raw_data = np.genfromtxt("heart.csv", delimiter=',', dtype=str, skip_header=1)

# Function to encode string columns to numbers
def encode_column(col):
    unique = np.unique(col)
    mapping = {val: i for i, val in enumerate(unique)}
    return np.array([mapping[v] for v in col], dtype=float)

# Split features and target
X_raw = raw_data[:, :-1]
y = raw_data[:, -1].astype(float)

# Encode columns that have strings
X = np.zeros_like(X_raw, dtype=float)
for i in range(X_raw.shape[1]):
    try:
        X[:, i] = X_raw[:, i].astype(float)
    except ValueError:
        X[:, i] = encode_column(X_raw[:, i])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Model trained successfully!")

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n Model Accuracy: {accuracy*100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# Classification Report
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Convertion of confusion matrix to labels
TN, FP, FN, TP = cm.ravel()

# Bar Graph for the disease prediction
labels = ['True Negative', 'False Positive', 'False Negative', 'True Positive']
counts = [TN, FP, FN, TP]
colors = ['green', 'yellow', 'red', 'lightblue']

plt.figure(figsize=(8,5))
plt.bar(labels, counts, color=colors)
plt.title('Heart Disease Prediction Results')
plt.ylabel('Number of Samples')
plt.show()

# Predict a new sample patient
sample_patient = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])
prediction = model.predict(sample_patient)

if prediction[0] == 1:
    print("RESULT: Heart Disease Detected")
else:
    print("RESULT: No Heart Disease")
