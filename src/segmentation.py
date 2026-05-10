import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA


def build_rfm(df):
    """Build RFM-like features for segmentation"""
    rfm = df[['tenure', 'MonthlyCharges', 'TotalCharges']].copy()
    rfm.columns = ['Recency', 'Frequency', 'Monetary']
    return rfm


def scale_features(rfm):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm)
    return X_scaled, scaler


def elbow_plot(X_scaled, save_path='outputs/elbow_plot.png'):
    inertia = []
    K = range(2, 10)
    for k in K:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertia.append(km.inertia_)

    plt.figure(figsize=(8, 4))
    plt.plot(K, inertia, marker='o', color='steelblue')
    plt.title('Elbow Method — Optimal Number of Clusters')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Inertia')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Elbow plot saved to {save_path}")


def run_kmeans(X_scaled, n_clusters=4):
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    return labels, km


def run_dbscan(X_scaled, eps=0.5, min_samples=5):
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_scaled)
    return labels


def cluster_plot(X_scaled, labels, save_path='outputs/cluster_plot.png'):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(8, 5))
    scatter = plt.scatter(
        X_pca[:, 0], X_pca[:, 1],
        c=labels, cmap='tab10', alpha=0.6, s=15
    )
    plt.colorbar(scatter, label='Cluster')
    plt.title('Customer Segments — PCA View')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Cluster plot saved to {save_path}")
