"""
tsne.py
-------
t-Distributed Stochastic Neighbor Embedding (t-SNE) for advanced visualization.
"""
from sklearn.manifold import TSNE
import pandas as pd

def apply_tsne(X, n_components=2, perplexity=30, n_iter=1000):
    """
    Apply t-SNE to high-dimensional data.
    Warning: Computationally expensive.
    """
    # Limit samples for performance in a web app context
    X_sample = X # Assuming X is already sampled outside if needed

    n_samples = X_sample.shape[0]
    if n_samples <= perplexity:
        perplexity = max(1, n_samples - 1)
        
    tsne = TSNE(n_components=n_components, perplexity=perplexity, max_iter=n_iter, random_state=42)


    tsne_results = tsne.fit_transform(X_sample)
    
    cols = [f'Dim{i+1}' for i in range(n_components)]
    df_tsne = pd.DataFrame(data=tsne_results, columns=cols)
    
    return df_tsne
