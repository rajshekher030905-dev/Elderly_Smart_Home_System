import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier


# ==========================================
# 1. Load dataset
# ==========================================

print("Loading dataset...")

df = pd.read_csv("activity_dataset.csv")

print()
print("Dataset loaded successfully!")
print("Total samples:", len(df))


# ==========================================
# 2. Separate features and labels
# ==========================================

X = df.drop("label", axis=1)
y = df["label"]

print()
print("Number of features:", X.shape[1])
print()
print("Activity distribution:")
print(y.value_counts())


# ==========================================
# 3. Create train/test split
# ==========================================

train_parts = []
test_parts = []

for label in y.unique():

    class_data = df[df["label"] == label]

    # Shuffle the samples
    class_data = class_data.sample(
        frac=1,
        random_state=42
    )

    # 80% training
    split_point = int(len(class_data) * 0.80)

    train_parts.append(
        class_data.iloc[:split_point]
    )

    test_parts.append(
        class_data.iloc[split_point:]
    )


train_data = pd.concat(train_parts)
test_data = pd.concat(test_parts)


X_train = train_data.drop("label", axis=1)
y_train = train_data["label"]

X_test = test_data.drop("label", axis=1)
y_test = test_data["label"]


print()
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. Create Random Forest
# ==========================================

print()
print("Creating Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# ==========================================
# 5. Train
# ==========================================

print()
print("Training model...")

model.fit(
    X_train,
    y_train
)

print("Training completed!")


# ==========================================
# 6. Test model
# ==========================================

print()
print("Testing model...")

predictions = model.predict(X_test)


# ==========================================
# 7. Calculate accuracy manually
# ==========================================

correct = 0
total = len(y_test)

for actual, predicted in zip(y_test, predictions):

    if actual == predicted:
        correct += 1


accuracy = (correct / total) * 100


print()
print("==========================================")
print("           MODEL RESULTS")
print("==========================================")

print()
print("Correct predictions:", correct)
print("Total test samples:", total)

print(
    f"Accuracy: {accuracy:.2f}%"
)


# ==========================================
# 8. Show prediction counts
# ==========================================

print()
print("Predicted activities:")

prediction_counts = pd.Series(predictions).value_counts()

print(prediction_counts)


# ==========================================
# 9. Save model
# ==========================================

model_file = "activity_model.pkl"

joblib.dump(
    model,
    model_file
)


print()
print("==========================================")
print("MODEL SAVED SUCCESSFULLY!")
print("File:", model_file)
print("==========================================")