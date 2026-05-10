import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def prepare_features(df):
    drop_cols = ['customerID', 'KMeans_Cluster', 'DBSCAN_Cluster']
    drop_cols = [c for c in drop_cols if c in df.columns]
    X = df.drop(columns=drop_cols + ['Churn'])
    y = df['Churn']
    return X, y


def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_auc = roc_auc_score(
        y_test, lr.predict_proba(X_test)[:, 1]
    )
    print(f"Logistic Regression AUC: {lr_auc:.4f}")

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_auc = roc_auc_score(
        y_test, rf.predict_proba(X_test)[:, 1]
    )
    print(f"Random Forest AUC:        {rf_auc:.4f}")
    print("\nClassification Report (Random Forest):")
    print(classification_report(y_test, rf.predict(X_test)))

    return rf, X_train, X_test, y_train, y_test


def feature_importance_plot(
    model, feature_names,
    save_path='outputs/feature_importance.png'
):
    importances = pd.Series(
        model.feature_importances_, index=feature_names
    )
    importances.nlargest(12).sort_values().plot(
        kind='barh', figsize=(8, 6), color='steelblue'
    )
    plt.title('Top 12 Features — Churn Prediction')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Feature importance saved to {save_path}")


def save_model(model, path='models/churn_model.pkl'):
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {path}")


def load_model(path='models/churn_model.pkl'):
    with open(path, 'rb') as f:
        return pickle.load(f)
