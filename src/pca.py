"""
pca.py
------
Réduction de dimensionnalité pour visualisation
"""
from sklearn.decomposition import PCA
import pandas as pd

def apply_pca(X, n_components=2):
    pca = PCA(n_components=n_components)
    principal_components = pca.fit_transform(X)
    
    cols = [f'PC{i+1}' for i in range(n_components)]
    df_pca = pd.DataFrame(data=principal_components, columns=cols)
    return df_pca, pca.explained_variance_ratio_
