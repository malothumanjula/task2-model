# Project 2 - Data Classification Using AI
# Iris Flower Classification

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load the Iris dataset
iris = load_iris()

# Features and target labels
X = iris.data
y = iris.target

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train the model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Predict using test data
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

# Flower names
flower_names = iris.target_names

print("\n========== AI CLASSIFICATION PROJECT ==========")

print("\nSample Predictions:")

for i in range(5):
    actual = flower_names[y_test[i]]
    predicted = flower_names[predictions[i]]

    print(f"Flower {i+1}")
    print(f"Actual Class    : {actual}")
    print(f"Predicted Class : {predicted}")
    print("--------------------------------")

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

if accuracy >= 0.9:
    print("Result: Excellent model performance!")
elif accuracy >= 0.8:
    print("Result: Good model performance!")
else:
    print("Result: Model needs improvement.")

print("\nProject Completed Successfully!")