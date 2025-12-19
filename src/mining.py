"""
mining.py
---------
Association Rule Mining (Apriori) for discovering patterns in network traffic.
"""
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

def mine_association_rules(df, min_support=0.01, min_confidence=0.5):
    """
    Generate Association Rules from categorical data.
    Note: Requires dataset to be One-Hot Encoded or Discretized.
    For NSL-KDD, we often work with categorical flags or discretized numericals.
    """
    # Simply using the One-Hot Encoded version passed would be too large/sparse.
    # We should focus on key categorical columns for mining if raw DF is passed,
    # or handle the boolean DF if preprocessed.
    
    # Assuming 'df' is the boolean DataFrame (One-Hot Encoded)
    # We use 'use_colnames=True' to get readable itemsets
    
    # Limit to reasonable size to prevent OOM on web app
    if df.shape[1] > 50:
        # Select top features by variance or simple truncation for demo
        # Or just expect the user to pass a smaller subset.
        pass

    frequent_itemsets = apriori(df, min_support=min_support, use_colnames=True)
    
    if frequent_itemsets.empty:
        return pd.DataFrame()

    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    
    # Sorting by Lift (strength of association)
    rules = rules.sort_values(by="lift", ascending=False)
    
    return rules
