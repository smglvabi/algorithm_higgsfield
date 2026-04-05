import pandas as pd

train_users = pd.read_csv("data/train_users.csv")
train_properties = pd.read_csv("data/train_users_properties.csv")
train_purchases = pd.read_csv("data/train_users_purchases.csv")
train_quizzes = pd.read_csv("data/train_users_quizzes.csv", low_memory=False)
train_transactions = pd.read_csv("data/train_users_transaction_attempts_v1.csv", low_memory=False)

test_users = pd.read_csv("data/test_users.csv")
test_purchases = pd.read_csv("data/test_users_purchases.csv")
test_quizzes = pd.read_csv("data/test_users_quizzes.csv", low_memory=False)
test_transactions = pd.read_csv("data/test_users_transaction_attempts_v1.csv", low_memory=False)


def build_features(users, purchases, quizzes, transactions):
    features = users[["user_id"]].copy()
    purchases_features["has_purchase"] = (purchases_features["purchases_count"] > 0).astype(int)

    transaction_features["transactions_per_purchase"] = (
    transaction_features["transaction_attempts"] /
    purchases_features["purchases_count"].replace(0, 1)
)
    
    transaction_features["is_risky_user"] = (
    (transaction_features["failed_ratio"] > 0.4) |
    (transaction_features["failed_payments"] >= 2)
).astype(int)
    # =========================
    # 1. purchases features
    # =========================
    purchases_features = purchases.groupby("user_id").agg(
        purchases_count=("transaction_id", "count"),
        total_purchase_amount=("purchase_amount_dollars", "sum"),
        avg_purchase_amount=("purchase_amount_dollars", "mean"),
        unique_purchase_types=("purchase_type", "nunique"),
    ).reset_index()

    # =========================
    # 2. quizzes features
    # =========================
    quiz_features = quizzes.groupby("user_id").agg(
        quiz_count=("user_id", "size"),
        unique_sources=("source", "nunique"),
        unique_flow_types=("flow_type", "nunique"),
        unique_roles=("role", "nunique"),
    ).reset_index()

    # one-hot-like simple counts / flags from quiz answers
 #   role_dummies = pd.get_dummies(quizzes[["user_id", "role"]], columns=["role"])
  #  role_dummies = role_dummies.groupby("user_id").max().reset_index()

   # source_dummies = pd.get_dummies(quizzes[["user_id", "source"]], columns=["source"])
    #source_dummies = source_dummies.groupby("user_id").max().reset_index()

    # =========================
    # 3. transactions features
    # =========================
    tx = transactions.copy()

    # failure_code пустой = успех, не пустой = фейл
    tx["failure_code"] = tx["failure_code"].astype(str)
    tx["is_failed"] = (~tx["failure_code"].isin(["nan", "None", "", "null"])).astype(int)
    tx["is_successful"] = 1 - tx["is_failed"]

    transaction_features = tx.groupby("user_id").agg(
        transaction_attempts=("transaction_id", "count"),
        total_transaction_amount=("amount_in_usd", "sum"),
        avg_transaction_amount=("amount_in_usd", "mean"),
        failed_payments=("is_failed", "sum"),
        successful_payments=("is_successful", "sum"),
        unique_payment_methods=("payment_method_type", "nunique"),
        unique_card_brands=("card_brand", "nunique"),
        unique_failure_codes=("failure_code", "nunique"),
    ).reset_index()

    # доля неуспешных транзакций
    transaction_features["failed_ratio"] = (
        transaction_features["failed_payments"] /
        transaction_features["transaction_attempts"].replace(0, 1)
    )

    # prepaid / virtual / business
    for col in ["is_prepaid", "is_virtual", "is_business"]:
        if col in tx.columns:
            tx[col] = tx[col].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)

    extra_tx = tx.groupby("user_id").agg(
        prepaid_cards_used=("is_prepaid", "max"),
        virtual_cards_used=("is_virtual", "max"),
        business_cards_used=("is_business", "max"),
        wallets_used=("digital_wallet", "nunique"),
        countries_used=("billing_address_country", "nunique"),
    ).reset_index()

    # =========================
    # 4. merge all
    # =========================
    for part in [
        purchases_features,
        quiz_features,
     #   role_dummies,
     #   source_dummies,
        transaction_features,
        extra_tx,
    ]:
        features = features.merge(part, on="user_id", how="left")

    # fill missing
    features = features.fillna(0)

    return features


train_features = build_features(
    train_users,
    train_purchases,
    train_quizzes,
    train_transactions
)

test_features = build_features(
    
    test_users,
    test_purchases,
    test_quizzes,
    test_transactions
)

train_features.to_csv("train_features.csv", index=False)
test_features.to_csv("test_features.csv", index=False)

print("done")
print(train_features.head())
print(test_features.head())

# ========= BUILD FEATURES =========
train_features = build_features(
    train_users,
    train_purchases,
    train_quizzes,
    train_transactions
)

test_features = build_features(
    test_users,
    test_purchases,
    test_quizzes,
    test_transactions
)

# ========= ADD TARGET =========
train_features = train_features.merge(
    train_users[["user_id", "churn_status"]],
    on="user_id",
    how="left"
)

# ========= SAVE =========
train_features.to_csv("train_features.csv", index=False)
test_features.to_csv("test_features.csv", index=False)

# ========= DEBUG =========
print("done")
print(train_features.head())
print(test_features.head())
print("shapes:", train_features.shape, test_features.shape)

print("train_users columns:", train_users.columns.tolist())
print("train_purchases columns:", train_purchases.columns.tolist())
print("train_quizzes columns:", train_quizzes.columns.tolist())
print("train_transactions columns:", train_transactions.columns.tolist())