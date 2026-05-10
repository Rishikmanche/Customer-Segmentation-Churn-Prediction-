import pandas as pd
import numpy as np


def load_and_clean(path):
    df = pd.read_csv(path)

    # Fix TotalCharges loaded as string
    df['TotalCharges'] = pd.to_numeric(
        df['TotalCharges'], errors='coerce'
    )
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Encode target
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

    # Binary yes/no columns
    binary_cols = [
        'Partner', 'Dependents', 'PhoneService',
        'PaperlessBilling', 'MultipleLines',
        'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport',
        'StreamingTV', 'StreamingMovies'
    ]
    for col in binary_cols:
        df[col] = df[col].map(
            {'Yes': 1, 'No': 0, 'No phone service': 0,
             'No internet service': 0}
        )

    # One-hot encode
    df = pd.get_dummies(
        df,
        columns=['Contract', 'PaymentMethod', 'InternetService'],
        drop_first=True
    )

    return df
