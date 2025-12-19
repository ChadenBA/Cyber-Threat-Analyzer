"""
isolation_forest.py
-------------------
Détection d'anomalies avec Isolation Forest
"""

from sklearn.ensemble import IsolationForest

def train_isolation_forest(X):
    """
    Entraîner le modèle Isolation Forest
    """
    model = IsolationForest(
        n_estimators=100,
        contamination=0.1,
        random_state=42
    )
    model.fit(X)
    return model


def predict_anomalies(model, X):
    """
    Prédiction :
    1  -> normal
    -1 -> anomalie
    """
    return model.predict(X)
