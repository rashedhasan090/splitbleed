"""Example script demonstrating common ML train/test split leakage bugs."""

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler


def leaky_holdout(df: pd.DataFrame):
    # 1. Whole-dataset mean imputation before splitting
    df["income"] = df["income"].fillna(df["income"].mean())
    X = df.drop(columns=["label"])
    y = df["label"]

    # 2. Scaling on full dataset before train_test_split
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

    # 3. Refitting PCA on X_test instead of calling .transform()
    pca = PCA(n_components=5)
    X_train = pca.fit_transform(X_train)
    X_test = pca.fit_transform(X_test)
    return X_train, X_test, y_train, y_test


def leaky_cv_and_smote(X, y):
    # 4. Oversampling with SMOTE before cross-validation
    X_res, y_res = SMOTE().fit_resample(X, y)
    return cross_val_score(LogisticRegression(), X_res, y_res, cv=5)
