"""
KM-SMOTE: KMedoids-based Synthetic Minority Oversampling Technique.

Implementation of Algorithm 1 from the paper:
  "An oversampling algorithm to balance high-dimensional and noisy data"

The algorithm combines KMedoids clustering with SMOTE to generate synthetic
samples that are robust to noise and effective in high-dimensional spaces.

Steps (per minority class):
  1. Apply KMedoids clustering to partition minority class data around medoids.
  2. For each cluster, compute a weight proportional to its size.
  3. Generate N = weight * total_to_generate synthetic samples per cluster
     using SMOTE interpolation with k nearest neighbors.
"""

import numpy as np
import collections
from sklearn_extra.cluster import KMedoids
from sklearn.neighbors import NearestNeighbors


class KMSMOTE:
    """
    KM-SMOTE oversampling algorithm.

    Parameters
    ----------
    distance : str, default='manhattan'
        Distance metric for KMedoids clustering and NearestNeighbors.
        Use 'manhattan' (L1 norm) or 'euclidean' (L2 norm).
        The paper shows L1 is more effective in high-dimensional settings.
    n_clusters : int, default=2
        Number of clusters for KMedoids. Should be chosen based on data
        distribution (e.g., elbow method, silhouette analysis).
    k_neighbors : int, default=5
        Number of nearest neighbors for SMOTE interpolation.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    def __init__(self, distance='manhattan', n_clusters=2, k_neighbors=5,
                 random_state=42):
        self.distance = distance
        self.n_clusters = n_clusters
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def fit_resample(self, X, y):
        """
        Resample the dataset by generating synthetic minority class samples.

        Follows Algorithm 1 from the paper:
          - Identify all classes except the majority class.
          - For each minority class:
              a) Apply KMedoids clustering.
              b) Distribute synthetic sample generation across clusters
                 proportionally to cluster size.
              c) Use SMOTE (linear interpolation between k-nearest neighbors)
                 to generate samples within each cluster.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Feature matrix.
        y : np.ndarray of shape (n_samples,)
            Label vector.

        Returns
        -------
        X_resampled : np.ndarray
            Augmented feature matrix (original + synthetic samples).
        y_resampled : np.ndarray
            Augmented label vector.
        """
        rng = np.random.RandomState(self.random_state)

        X = np.asarray(X)
        y = np.asarray(y)

        # Initialize X_resampled, y_resampled ← X, y
        X_resampled = list(X)
        y_resampled = list(y)

        # Identify majority class
        counter = collections.Counter(y_resampled)
        majority_class = max(counter, key=counter.get)
        majority_count = counter[majority_class]

        # classes $\leftarrow$ All classes except the majority class
        classes = [c for c in counter.keys() if c != majority_class]

        for minority_class in classes:
            # $X_{subset} \leftarrow \{x \in X : y(x) = minority\_class\}$
            mask = np.array(y) == minority_class
            X_subset = X[mask]
            total_minority = len(X_subset)

            # $total\_to\_generate \leftarrow samples\ in\ majority\ class - total\_minority$
            total_to_generate = majority_count - total_minority

            if total_to_generate <= 0 or total_minority == 0:
                continue

            # kmedoids <- KMedoids(n_clusters, distance)
            # Step 1: K-Medoids Clustering around robust medoids
            # Using k-medoids++ for better convergence as described in paper
            kmedoids = KMedoids(
                n_clusters=self.n_clusters,
                metric=self.distance,
                init='k-medoids++',
                random_state=self.random_state
            )

            # Train kmedoids on X_subset; assign data points to clusters
            clusters = kmedoids.fit_predict(X_subset)

            synthetic_samples = []
            synthetic_labels = []

            for cluster_label in np.unique(clusters):
                # cluster ← points assigned to this cluster
                cluster_points = X_subset[clusters == cluster_label]
                cluster_size = len(cluster_points)

                # $weight \leftarrow cluster\_size / total\_minority$
                weight = cluster_size / total_minority
                # $N \leftarrow round(weight \cdot total\_to\_generate)$
                N = int(np.round(weight * total_to_generate))

                if N <= 0:
                    continue

                # Train NearestNeighbors(k_neighbors, distance) on cluster
                actual_k = min(self.k_neighbors, cluster_size)
                nn = NearestNeighbors(
                    n_neighbors=actual_k,
                    metric=self.distance
                )
                nn.fit(cluster_points)
                
                # Step 2: Localized SMOTE generation
                # For each $x_i \in cluster$:
                #   $x_{nn} \leftarrow$ random neighbor from $k$-nearest
                #   $gap \leftarrow$ random value $\in [0, 1]$
                #   $S \leftarrow x_i + gap \cdot (x_{nn} - x_i)$
                indices = nn.kneighbors(cluster_points, return_distance=False)
                for _ in range(N):
                    idx = rng.randint(0, cluster_size)
                    
                    # Ensure we have neighbors to pick from
                    if actual_k > 1:
                        neighbor_idx = rng.choice(indices[idx][1:]) # Exclude self
                    else:
                        neighbor_idx = indices[idx][0]
                    
                    x_i = cluster_points[idx]
                    x_nn = cluster_points[neighbor_idx]
                    
                    gap = rng.rand()
                    synthetic_sample = x_i + gap * (x_nn - x_i)
                    
                    synthetic_samples.append(synthetic_sample)
                    synthetic_labels.append(minority_class)

            # $X_{resampled} \leftarrow X_{resampled} \cup synthetic\_samples$
            X_resampled.extend(synthetic_samples)
            y_resampled.extend(synthetic_labels)

        return np.array(X_resampled), np.array(y_resampled)

    def __repr__(self):
        return (
            f"KMSMOTE(distance='{self.distance}', n_clusters={self.n_clusters}, "
            f"k_neighbors={self.k_neighbors}, random_state={self.random_state})"
        )
