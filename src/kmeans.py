"""
kmeans.py
----------
Détection d'anomalies réseau avec K-Means
"""

from sklearn.cluster import KMeans
import numpy as np

def train_kmeans(X, n_clusters=2):
    """
    Entraîner le modèle K-Means
    """
    model = KMeans(n_clusters=n_clusters, random_state=42)
    model.fit(X)
    return model


def detect_anomalies(model, X):
    """
    Détecter les anomalies selon la distance au centroïde
    """
    distances = model.transform(X)
    anomaly_score = np.min(distances, axis=1)

    # Seuil simple (peut être amélioré)
    threshold = anomaly_score.mean()
    anomalies = anomaly_score > threshold

    return anomalies
