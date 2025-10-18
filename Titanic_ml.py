import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

# ---------------- Load training data ----------------
train_data = pd.read_csv("train.csv")

# ---------------- Stratified split ----------------
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_idx, test_idx in split.split(train_data, train_data["Survived"]):
    strat_train_set = train_data.loc[train_idx]
    strat_test_set = train_data.loc[test_idx]

strat_train_set.reset_index(drop=True, inplace=True)
strat_test_set.reset_index(drop=True, inplace=True)

# ---------------- Feature Engineering Function ----------------
def cleaner(df):
    # Family features
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Cabin → Deck
    df["Cabin"] = df["Cabin"].fillna("Unknown")
    df["Deck"] = df["Cabin"].apply(lambda x: x[0] if x != "Unknown" else "Unknown")

    # Name → Title
    df["Title"] = df["Name"].str.extract(r',\s*([^\.]+)\.', expand=False).str.strip()

    # Rare titles grouping
    rare_titles = ['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr',
                   'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']
    df["Title"] = df["Title"].replace(rare_titles, 'Rare')
    df["Title"] = df["Title"].replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})

    # Age bins
    df["Age_bin"] = pd.cut(df["Age"], bins=[0, 12, 20, 40, 60, 100], labels=False)

    # Fare bins
    df["Fare_bin"] = pd.qcut(df["Fare"].fillna(df["Fare"].median()), 5, labels=False)

    return df

# ---------------- Prepare training features ----------------
train_features = strat_train_set.drop(["Survived", "PassengerId", "Ticket"], axis=1)
train_labels = strat_train_set["Survived"].copy()
train_features = cleaner(train_features)
train_features = train_features.drop(["Cabin", "Name"], axis=1)  # drop after feature engineering

# ---------------- Prepare local test features ----------------
test_features = strat_test_set.drop(["Survived", "PassengerId", "Ticket"], axis=1)
test_labels = strat_test_set["Survived"].copy()
test_features = cleaner(test_features)
test_features = test_features.drop(["Cabin", "Name"], axis=1)  # drop after feature engineering

# ---------------- Define columns ----------------
num_cols = ["Age", "Fare", "FamilySize", "Age_bin", "Fare_bin"]
cat_cols = ["Sex", "Embarked", "Deck", "Title", "Pclass", "IsAlone"]

# ---------------- Pipelines ----------------
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown='ignore'))
])

full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

# ---------------- Transform features ----------------
prepared_train = full_pipeline.fit_transform(train_features)
prepared_test = full_pipeline.transform(test_features)

# ---------------- Train Logistic Regression ----------------
log_reg = LogisticRegression(max_iter=1000, C=0.8, solver='liblinear')
log_reg.fit(prepared_train, train_labels)

# ---------------- Local Test Evaluation ----------------
log_pred = log_reg.predict(prepared_test)
print("Test Accuracy (Logistic Regression):", accuracy_score(test_labels, log_pred))

# ---------------- Cross-validation ----------------
cv_scores = cross_val_score(log_reg, prepared_train, train_labels, cv=5, scoring="accuracy")
print("Logistic Regression CV Accuracy:", cv_scores)
print("Logistic Regression CV Mean:", cv_scores.mean())

# ---------------- Feature Importance ----------------
feature_names = list(num_cols) + list(full_pipeline.named_transformers_['cat']['encoder'].get_feature_names_out(cat_cols))
coef_df = pd.DataFrame({"Feature": feature_names, "Coefficient": log_reg.coef_[0]})
coef_df = coef_df.sort_values(by="Coefficient", key=abs, ascending=False)
print("\nTop Features:\n", coef_df.head(10))

# ---------------- Generate Kaggle Submission ----------------
kaggle_test = pd.read_csv("test.csv")
kaggle_passenger_ids = kaggle_test["PassengerId"]

kaggle_features = kaggle_test.drop(["PassengerId", "Ticket"], axis=1)
kaggle_features = cleaner(kaggle_features)
kaggle_features = kaggle_features.drop(["Cabin", "Name"], axis=1)
prepared_kaggle = full_pipeline.transform(kaggle_features)

kaggle_pred = log_reg.predict(prepared_kaggle)

submission = pd.DataFrame({
    "PassengerId": kaggle_passenger_ids,
    "Survived": kaggle_pred
})

submission.to_csv("titanic_submission.csv", index=False)
print("Submission file 'titanic_submission.csv' created!")
