import pandas as pd

# Create a simple dataset for SVM classification
data = {
    'Feature1': [2, 3, 4, 5, 6, 7, 8, 9],
    'Feature2': [8, 7, 6, 5, 4, 3, 2, 1],
    'Label':    [0, 0, 0, 0, 1, 1, 1, 1]  # Binary classification labels
}

# Convert to DataFrame
df = pd.DataFrame(data)

print(df)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# Features and labels
X = df[['Feature1', 'Feature2']]
y = df['Label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# SVM Model
model = SVC(kernel='linear')  # you can use 'rbf', 'poly' etc.
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)
print("Predictions:", y_pred)
