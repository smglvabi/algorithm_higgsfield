import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from lightgbm import LGBMClassifier

# ========= LOAD =========
train = pd.read_csv("train_features.csv")
test = pd.read_csv("test_features.csv")

# ========= SPLIT =========
X = train.drop(columns=["user_id", "churn_status"])
y = train["churn_status"]

X_test_final = test.drop(columns=["user_id"])

# train/valid split
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ========= MODEL =========
model = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
    ("clf", LGBMClassifier(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=128,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    ))
])

# ========= TRAIN =========
print("🚀 start training...")
model.fit(X_train, y_train)
print("✅ training done")

# ========= FEATURE IMPORTANCE =========
clf = model.named_steps["clf"]

importances = clf.feature_importances_
features = X.columns

imp_df = pd.DataFrame({
    "feature": features,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\n=== 🔥 TOP FEATURES ===")
print(imp_df.head(10))

# ========= VALIDATION =========
pred = model.predict(X_valid)

print("\n=== 📊 VALIDATION ===")
print(classification_report(y_valid, pred))

# ========= PREDICT TEST =========
test_pred = model.predict(X_test_final)

# ========= SAVE =========
submission = pd.DataFrame({
    "user_id": test["user_id"],
    "churn_status": test_pred
})

submission.to_csv("submission.csv", index=False)

print("\n✅ submission.csv saved")