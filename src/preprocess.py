"""
preprocess.py
--------------
Prétraitement des données réseau (NSL-KDD)
- Chargement du dataset
- Encodage des variables catégorielles
- Normalisation
- Séparation X / y
"""


import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df = pd.read_csv(path, header=None)
    return df

def preprocess_data(df):
    # Séparer features et labels
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # One-Hot Encoding
    X = pd.get_dummies(X)

    # ✅ IMPORTANT : forcer les noms de colonnes en string
    X.columns = X.columns.astype(str)

    # Normalisation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler
