```UMLRS - UNSUPERVISED MACHINE LEARNING & RECOMMENDER SYSTEMS
SECTION A - THEORY (20 MARKS)
Papers covered: Sept 2026 + May 2025 + Feb 2025
Each answer is written to fit a 5-mark question (about 6-8 lines / 5 points).

==================================================

1. Define unsupervised learning. [Sept 26 - 1]

Unsupervised learning is a branch of machine learning in which the algorithm is given 
only input features (X) and no labelled target (y). It tries to discover hidden structure, 
patterns, groups or relationships in the data on its own.

- No "correct answer" is supplied, so there is no training against labels 
and no accuracy in the supervised sense.
- Main tasks: clustering (K-Means, Hierarchical, DBSCAN), dimensionality 
reduction (PCA, SVD, t-SNE), association rule mining (Apriori), anomaly detection and recommender systems.
- Example: grouping customers by buying behaviour without knowing the groups in advance.

==================================================

2. How clustering helps in understanding customer behaviour + two industry examples. [Sept 26 - 5]

Clustering groups customers so that customers inside a group are similar (in spend, 
frequency, recency, products, demographics) and different from other groups. 
Each cluster becomes a customer segment whose profile (mean of every feature) can be studied.

How it helps:
- Reveals natural segments (e.g. high-value, bargain hunters, occasional buyers) 
that were not known earlier.
- Allows targeted marketing - a different offer/message per segment.
- Helps with retention - spot the segment that is likely to churn.
- Supports pricing, product placement and inventory planning per segment.

Industry examples:
- Retail / e-commerce - customer segmentation (RFM clustering) for personalised offers.
- Telecom / banking - grouping subscribers or account holders by usage / transaction 
behaviour for plan design, credit-risk and fraud detection.
(Others: healthcare patient grouping, document/news clustering, image segmentation.)

==================================================

3. Steps of K-Means (initialisation to convergence) + one drawback. [Sept 26 - 5]

1. Choose k, the number of clusters (using Elbow / Silhouette).
2. Initialise k centroids - randomly chosen data points (or k-means++ for smarter spreading).
3. Assignment step - assign each point to the nearest centroid (Euclidean distance).
4. Update step - recompute each centroid as the mean of all points assigned to it.
5. Repeat steps 3-4 until convergence: the centroids stop moving (change < tolerance), 
or the assignments no longer change, or the maximum number of iterations is reached.

The objective minimised is the WCSS / inertia = sum over clusters j = 1..k of the 
sum over points x in cluster Cj of ||x - mu_j||^2.

Drawback (any one): k must be specified in advance; results depend on the random 
initial centroids (can end in a local minimum); sensitive to outliers and feature scale; 
assumes roughly spherical, equal-sized clusters.

==================================================

4. What PCA tries to achieve; how max-variance directions are obtained; 
cumulative explained variance. [Sept 26 - 5]

Aim of PCA: to reduce a large number of correlated features to a smaller 
number of uncorrelated principal components that still retain most of the 
variance (information) of the original data. It simplifies the data, 
removes redundancy / multicollinearity, speeds up models and helps visualisation.

How the maximum-variance directions are found (simple terms):
1. Standardise the data (mean 0, std 1).
2. Compute the covariance (correlation) matrix of the features.
3. Find its eigenvectors and eigenvalues. Each eigenvector is a direction in feature 
space; its eigenvalue = variance of the data along that direction.
4. Sort eigenvectors by eigenvalue (largest first). The eigenvector with the biggest 
eigenvalue is PC1 = the direction of maximum variance; PC2 is the next largest direction, 
perpendicular to PC1, and so on.

Cumulative explained variance: explained variance ratio of PC_i = lambda_i / sum of all lambda. 
Its running total (cumulative sum) is plotted against the number of components. 
We pick the smallest number of components whose cumulative variance reaches a target (e.g. 90%) - the "elbow"/threshold point.

==================================================

5. Popularity-based vs Content-based vs Collaborative filtering; one situation where 
content-based is preferred. [Sept 26 - 5]

Popularity-based:
- Idea: Recommend the items that are most popular / highest rated / most purchased overall - 
same list for everybody.
- Personalised? No.

Content-based filtering:
- Idea: Recommend items similar in attributes (genre, description, category, tags) to 
items the user already liked - uses item features + the user's own history.
- Personalised? Yes.

Collaborative filtering:
- Idea: Recommend items liked by other users with similar tastes (user-based) or 
items rated similarly (item-based / matrix factorisation) - uses only the rating/interaction matrix, not item features.
- Personalised? Yes.

Content-based is preferred when there is a cold-start for items or too little rating data - 
e.g. a new item/new movie with no ratings yet, or a platform with few users (sparse ratings), 
or when the user has unique tastes with no similar users. Item descriptions are available
 so similar items can still be recommended.

==================================================

6. Silhouette method for the optimal number of clusters; significance of the 
silhouette coefficient. [May 25 - 5]

For every point i:
- a(i) = mean distance to the other points in its own cluster (cohesion)
- b(i) = mean distance to the points of the nearest other cluster (separation)

s(i) = (b(i) - a(i)) / max{a(i), b(i)},   and -1 <= s(i) <= 1

Method: run the clustering (e.g. K-Means) for k = 2, 3, 4 ...; compute the average
 silhouette score for each k (and a silhouette plot with Silhouette Visualizer); 
the k with the highest average silhouette (with clusters of reasonably equal width 
and few negative values) is the optimal number of clusters.

Significance of the coefficient:
- Close to +1 -> point is well matched to its cluster and far from others (good clustering).
- Around 0 -> point lies on the boundary between two clusters (overlap).
- Negative -> point is probably assigned to the wrong cluster.
- It needs no ground-truth labels, so it works for unsupervised validation.

==================================================

7. Working of DBSCAN and its key parameters. [May 25 - 5]

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) forms clusters 
from dense regions of points separated by low-density regions; points in sparse 
regions are labelled noise/outliers. It needs no k and finds arbitrary-shaped clusters.

Key parameters:
- eps (epsilon) - radius of the neighbourhood around a point.
- min_samples (MinPts) - minimum number of points within epsilon (including itself) 
for a point to be dense.

Working:
1. For each point, find all points within distance epsilon.
2. If a point has >= MinPts neighbours -> core point. A non-core point within 
epsilon of a core point -> border point. Otherwise -> noise.
3. Pick an unvisited core point, start a new cluster, and add all points density-reachable 
from it (expand through neighbouring core points).
4. Repeat until all points are visited; unassigned points remain noise (label -1).

(Epsilon is usually chosen from the k-distance / nearest-neighbour "knee" plot.)

==================================================

8. Steps in PCA; how eigenvalues and eigenvectors are used. [May 25 - 5]

1. Standardise the features (zero mean, unit variance).
2. Compute the covariance matrix (or correlation matrix) of the standardised data.
3. Compute eigenvalues and eigenvectors of that matrix.
4. Sort eigenvalues in descending order and arrange eigenvectors accordingly.
5. Select the top-k components using cumulative explained variance (e.g. >= 90%).
6. Project the data: Z = X . W_k, where W_k holds the k chosen eigenvectors.

Role of eigenvectors / eigenvalues:
- Eigenvectors = the principal-component directions (new axes); their entries (loadings) 
show how much each original feature contributes to the PC; they are orthogonal to each other.
- Eigenvalues = the amount of variance captured along each eigenvector. Explained-variance 
ratio = lambda_i / sum of lambda, used to decide how many components to keep.

==================================================

9. Matrix factorisation in recommenders; how SVD helps collaborative filtering. [May 25 - 5]

Matrix factorisation decomposes the large, sparse user-item rating matrix R (m x n) into 
the product of two smaller low-rank matrices - a user-factor matrix P (m x k) and an 
item-factor matrix Q (n x k), so R ~ P . Q-transpose. The k latent factors (e.g. 
"action-ness", "price-sensitivity") describe both users and items. A missing rating 
is predicted as the dot product of the user's and item's latent vectors.

SVD: R = U . Sigma . V-transpose, where U = user-factor matrix, Sigma = diagonal 
matrix of singular values (importance of factors), V-transpose = item-factor matrix. 
Keeping only the top-k singular values gives the best rank-k approximation of R.

How it helps collaborative filtering:
- Captures hidden tastes -> finds similarity even when two users share few 
rated items (handles sparsity).
- Fills the unknown cells of the matrix with predicted ratings -> rank unseen 
items and give top-N recommendations.
- Reduces dimensionality / noise and is scalable (in practice, a regularised 
SVD trained by SGD - e.g. Surprise SVD - is used).

==================================================

10. Key applications of SVD. [Feb 25 - 5]

1. Recommender systems - matrix factorisation for collaborative filtering (Netflix-style).
2. Dimensionality reduction / PCA - PCA can be computed through SVD of the 
centred data; truncated SVD for sparse data.
3. Latent Semantic Analysis (LSA) - topic discovery in text/document-term matrices.
4. Image compression & noise removal - keep the top-k singular values.
5. Pseudo-inverse and least-squares - solving linear systems, computing matrix 
rank and condition number.
Others: data compression, feature extraction, face recognition (eigenfaces).

==================================================

11. Use of the cophenetic correlation coefficient in clustering. [Feb 25 - 5]

In hierarchical clustering the cophenetic distance between two points is the height 
(dissimilarity level) in the dendrogram at which the two points are first merged into the same cluster.

The cophenetic correlation coefficient (CCC) is the correlation between the original 
pairwise distances and the cophenetic distances. It measures how faithfully 
the dendrogram preserves the original pairwise distances.

- Value lies between -1 and 1; close to 1 -> dendrogram is a good representation
 of the data; low value -> distortion.
- Use: to compare linkage methods (single, complete, average, centroid, ward) - 
choose the one with the highest CCC.
- Computed in Python with scipy.cluster.hierarchy.cophenet(Z, pdist(X)).

==================================================

12. Density-based clustering; DBSCAN advantages and working steps. [Feb 25 - 5]

Density-based clustering defines a cluster as a contiguous region of high point 
density separated from other such regions by areas of low density; points in 
low-density areas are noise. DBSCAN is the standard algorithm (parameters epsilon and MinPts).

Advantages:
- No need to specify the number of clusters in advance.
- Finds arbitrarily shaped clusters (not only spherical).
- Identifies noise/outliers explicitly and is robust to them.
- Only two parameters; efficient with a spatial index.

Working steps:
1. Choose epsilon and MinPts.
2. For each point, count neighbours within epsilon -> label core / border / noise.
3. Start a cluster from an unvisited core point and add all density-reachable points 
(expanding through other core points).
4. Repeat for remaining unvisited core points; leftover points = noise.

(Limitations: difficult with clusters of very different densities and in 
high dimensions; sensitive to epsilon.)

==================================================

13. Deciding the appropriate number of clusters in Agglomerative Hierarchical 
Clustering. [Feb 25 - 5]

1. Build the dendrogram (e.g. Ward linkage) - it shows merges from n clusters 
down to 1 and the distance at which each merge happens.
2. Cut the dendrogram at the longest vertical gap - draw a horizontal line where
 the vertical distance between successive merges is the largest without crossing
 any merge; the number of vertical lines it cuts = number of clusters.
3. Cross-check with Silhouette score (highest average), Calinski-Harabasz (high)
 and Davies-Bouldin (low) for different cluster counts.
4. Use the elbow / jump in the merge-distance (linkage) plot.
5. Validate with business interpretability (clusters must be meaningful and of
 reasonable size) and compare linkage methods using the cophenetic correlation.```



*Feb qp*

!pip install yellowbrick

from pathlib import Path
import json, math, random, time, warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (silhouette_score, silhouette_samples, calinski_harabasz_score,
                             davies_bouldin_score, mean_squared_error)
from sklearn.model_selection import KFold
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.cluster.hierarchy import linkage, dendrogram, cophenet
from scipy.spatial.distance import pdist, euclidean, cityblock, minkowski
from yellowbrick.cluster import SilhouetteVisualizer
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
==================================================================================================================
(a) Conduct exploratory data analysis (EDA) and apply necessary pre-processing steps 
to prepare the data for PCA and clustering, (7 marks)
How many eigenvectors are needed to retain 90% of the variance of the original data? (3 marks) 
and Display the top 5 eigenvalues and their corresponding eigenvectors. (4 marks)
Note: Don't consider target column fetal_health in PCA and clustering.
==================================================================================================================
# Load Dataset
df = pd.read_csv('fetal_health.csv')

# ==================== EDA ====================

print("================ Dataset Head ================")
print(df.head())

print("\n================ Dataset Shape ================")
print(df.shape)

print("\n================ Dataset Information ================")
df.info()

print("\n================ Null Values Count ================")
print(df.isna().sum())

print("\n================ Duplicate Rows ================")
print(df.duplicated().sum())

print("\n================ Unique Values Count ================")
print(df.nunique())

# Remove Duplicate Rows
df = df.drop_duplicates()

print("\nShape after removing duplicates:", df.shape)

# Boxplot (excluding target column)
plt.figure(figsize=(20, 10))
sns.boxplot(data=df.drop(columns=['fetal_health']))
plt.xticks(rotation=45)
plt.title("Feature Distribution")
plt.show()

# Correlation Heatmap (excluding target column)
plt.figure(figsize=(18, 10))
sns.heatmap(df.drop(columns=['fetal_health']).corr(),
            annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# ==================== PREPROCESSING ====================

# Exclude target column
X = df.drop('fetal_health', axis=1)

# Handle Missing Values
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

standardized = pd.DataFrame(X_scaled, columns=X.columns)

print("\n================ Standardized Data ================")
print(standardized.head())

# ==================== PCA ====================

pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# Calculate Cumulative Explained Variance
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

# Find Components Required for 90% Variance
n_components = np.argmax(cumulative_variance >= 0.90) + 1

print("\nNumber of eigenvectors needed to retain 90% variance:",
      n_components)

print("Variance Retained:",
      cumulative_variance[n_components - 1] * 100, "%")

# Plot Cumulative Explained Variance
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(cumulative_variance) + 1),
         cumulative_variance, marker='o')

plt.axhline(y=0.90, color='red', linestyle='--')
plt.axvline(x=n_components, color='green', linestyle='--')

plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Explained Variance vs Number of Components")
plt.grid(True)
plt.show()

# ==================== TOP 5 EIGENVALUES AND EIGENVECTORS ====================

eigenvalues = pca.explained_variance_[:5]
eigenvectors = pca.components_[:5]

print("\n================ Top 5 Eigenvalues ================")
print(eigenvalues)

print("\n================ Top 5 Eigenvectors ================")

eigenvectors_df = pd.DataFrame(
    eigenvectors,
    columns=X.columns,
    index=['PC1', 'PC2', 'PC3', 'PC4', 'PC5']
)

print(eigenvectors_df)

# Variance Explained by Top 5 Components
total_variance = pca.explained_variance_ratio_[:5].sum()

print("\nVariance Explained by Top 5 Components:")
print(total_variance * 100, "%")

The dataset contains 2,126 records and 22 columns, with no missing values. 
A total of 13 duplicate records were identified and removed.

Boxplots help identify outliers, while the correlation heatmap shows 
relationships and dependencies among the numerical features.

The target column fetal_health was excluded, and the remaining 21 features
were standardized using StandardScaler.

PCA was applied to reduce dimensionality. The minimum number of principal 
components required to retain 90% of the variance was identified.

Eigenvalues indicate the variance captured by each principal component, 
while eigenvectors represent the contribution of the original features to the principal components.

===================================================
(b) Identify the ideal number of K-means clusters based on principal components retaining 
90% explained variance, and visualize the results with the SilhouetteVisualizer.

===========================================
k_values = range(2, 11)
silhouette_scores = {}
fig,axes = plt.subplots(2,5,figsize=(20,10))
for ax,k in zip(axes.flatten(),k_values):
    model  = KMeans(n_clusters=k, random_state=42, n_init=10)
    visualizer = SilhouetteVisualizer(model, colors='yellowbrick', ax=ax)
    visualizer.fit(X_pca)
    silhouette_scores[k] = visualizer.silhouette_score_
    ax.set_title(f'K={k}, score={visualizer.silhouette_score_:.3f}')
plt.tight_layout()
plt.show()

Silhouette scores were calculated for different cluster values (K = 2 to 10)
to identify the optimal number of clusters

K = 2 gives the highest silhouette score of 0.200, indicating it
is the best clustering choice among the tested values.

As the number of clusters increases, the silhouette score generally decreases, 
indicating weaker cluster separation.

Negative silhouette values in some clusters indicate overlapping clusters 
and possible incorrect assignments of data points.

Overall, K = 2 is the optimal choice among the tested values. However,
the low silhouette score suggests that the clusters are not very well separated.

=================================================
(c) Generate dendrograms for the top 20 clusters using five different linkage methods. 
Use principal components explaining 90% of the variance, compute the cophenetic correlation 
coefficient for each method, and print the results for comparison.
====================================================
methods = ['single','complete','average','centroid','ward']
distances = pdist(X_pca, metric='euclidean')
ccc_results = []
plt.figure(figsize=(20,18))

for i,method in enumerate(methods):
  Z = linkage(distances, method=method)
  c, coph_dists = cophenet(Z, distances)
  ccc_results.append({'Linkage Method': method, 'Cophenetic Correlation Coefficient': c})

  # Plot dendrogram
  plt.subplot(3, 2, i + 1)
  dendrogram(Z,truncate_mode='lastp',p=20,leaf_rotation=90,leaf_font_size=10)
  plt.title(f'{method.capitalize()} Linkage (CCC={c:.4f})')
  plt.xlabel('Clusters')
  plt.ylabel('Distance')

plt.tight_layout()
plt.show()

# Print CCC comparison
ccc_df = pd.DataFrame(ccc_results)

print("\n========== COPHENETIC CORRELATION COMPARISON ==========")
print(ccc_df)

# Identify best linkage method
best_method = ccc_df.loc[
    ccc_df['Cophenetic Correlation Coefficient'].idxmax()
]

print("\nBest Linkage Method:", best_method['Linkage Method'])
print("Highest CCC:", best_method['Cophenetic Correlation Coefficient'])

================
d) Partition the data into three clusters and evaluate the quality of each cluster 
by ranking them based on their within-cluster sum of squares (WCSS). 
Use PCA-transformed data that retains 90% of the variance.
=========
kmeans = KMeans(n_clusters=3, random_state=42, n_init = 10)
clusters = kmeans.fit_predict(X_pca)
wcss = []
for i in range(3):
  cluster_points = X_pca[clusters == i]
  centroid = kmeans.cluster_centers_[i]
  cluster_wcss = np.sum((cluster_points - centroid) ** 2)
  wcss.append(cluster_wcss)

wcss_df = pd.DataFrame({'cluster':['0','1','2'], 'WCSS':wcss})
wcss_df.sort_values(by='WCSS', ascending=False, inplace=True)

print(wcss_df)

plt.figure(figsize=(12, 10))

plt.scatter(X_pca[:, 0], X_pca[:, 1],
            c=clusters, cmap='Set2', s=18)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("K-Means Clustering with PCA (3 Clusters)")
plt.show()
==================================================
(e) Perform clustering on the data using both K-Means and Agglomerative methods 
without applying PCA, and compare their performance.

======================================================
models = {"K Means": KMeans(n_clusters =  2, random_state = 42, n_init= 20),
          "Agglomorative": AgglomerativeClustering(n_clusters = 2)}

results = []

for name, model in models.items():
  labels = model.fit_predict(X_scaled)
  results.append({
      "Model": name, "Silhouette Score": silhouette_score(X_scaled,labels),
      "Calinski Harabasz Score": calinski_harabasz_score(X_scaled,labels),
      "Davies Bouldin Score": davies_bouldin_score(X_scaled,labels)
  })
comparision = pd.DataFrame(results).set_index("Model")
display(comparision)

# Visualize comparison
comparision.plot(kind="bar", figsize=(12, 5))

plt.title("K-Means vs Agglomerative Clustering")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.show()

=====================================================================
3 (a)
Read the 'bread_basket.csv' file, perform required pre-processing, Build the Apriori ML model 
with minimum support 10% and print values of Lift greater than 2.

Use the dataset: bread_basket.csv

=======================================================================


basket = pd.read_csv('bread_basket.csv')
basket.head()

transactions = basket.apply(
    lambda row:[str(x).strip() for x in row.dropna() if str(x).strip()],axis=1).tolist()

#converting transaction into boolean matrix
encoder = TransactionEncoder()
encoded_data = encoder.fit(transactions).transform(transactions)

basket_matrix = pd.DataFrame(encoded_data, columns=encoder.columns_)

# Display dataset information
print("Total transaction",len(transactions))
print("unique items", basket_matrix.shape[1])

#Apply apriori algorithem with correct relative support of 10%
frequent_items = apriori(basket_matrix, min_support = 0.10, use_colnames = True)

#generate association rule with lift >2
rules = association_rules(frequent_items, metric = "lift", min_threshold = 2.0)
rule_columns =  ["antecedents", "consequents", "support", "confidence", "lift"]
display(rules[
    ["antecedents", "consequents", "support", "confidence", "lift"]
])

print("Frequent Itemsets:", len(frequent_items))
print("Association Rules:", len(rules))

frequent_03 = apriori(basket_matrix, min_support=0.03, use_colnames=True)

rules_03 = association_rules(
    frequent_03, metric="lift", min_threshold=2.0
).sort_values("lift", ascending=False)

display(rules_03[rule_columns].head(10))
=================================================
(b)
Develop a collaborative filtering recommendation system using Singular Value Decomposition
(SVD) to suggest the best books for a specific user. 
Evaluate the model's performance using RMSE. Use the dataset: BX-Book-Ratings.csv.

Use the dataset: BX-Book-Ratings.csv
=====================================================

# Step 1: Install and import libraries
!pip install scikit-surprise

import pandas as pd
import numpy as np
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate

# Step 2: Load dataset
ratings = pd.read_csv('Musical_Instruments_ratings.csv')

# Step 3: Filter active users and popular items
user_counts = ratings['UserID'].value_counts()
item_counts = ratings['ItemID'].value_counts()

active_users = user_counts[user_counts >= 15].index
popular_items = item_counts[item_counts >= 20].index

ratings_model = ratings[
    ratings['UserID'].isin(active_users) &
    ratings['ItemID'].isin(popular_items)
].copy()

print("Filtered Dataset Shape:", ratings_model.shape)

# Step 4: Prepare data for recommendation model
reader = Reader(rating_scale=(1, 5))

data = Dataset.load_from_df(
    ratings_model[['UserID', 'ItemID', 'Rating']],
    reader
)

# Step 5: Build SVD collaborative filtering model
model = SVD(n_factors=16, n_epochs=8, random_state=42)

# Step 6: Perform 3-fold cross-validation
results = cross_validate(
    model, data, measures=['RMSE'], cv=3, verbose=True
)

print("\nMean 3-Fold RMSE:", round(results['test_rmse'].mean(), 4))

# Step 7: Train model on complete filtered dataset
trainset = data.build_full_trainset()
model.fit(trainset)

# Step 8: Recommend top 5 items to a specific user
user_id = ratings_model['UserID'].iloc[0]

rated_items = ratings_model[
    ratings_model['UserID'] == user_id
]['ItemID'].tolist()

unrated_items = [
    item for item in ratings_model['ItemID'].unique()
    if item not in rated_items
]

predictions = [
    (item, model.predict(user_id, item).est)
    for item in unrated_items
]

top_5 = sorted(
    predictions, key=lambda x: x[1], reverse=True
)[:5]

# Print the recommendations generated in Step 8
print(f"Top 5 book recommendations for User {user_id}:")
print("=" * 45)
for rank, (item, est_rating) in enumerate(top_5, 1):
    print(f"{rank}. Item ID: {item:<12} | Predicted Rating: {est_rating:.2f}")

=================

*May qp*

from pathlib import Path
import json, math, random, time, warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (silhouette_score, silhouette_samples, calinski_harabasz_score,
                             davies_bouldin_score, mean_squared_error)
from sklearn.model_selection import KFold
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.cluster.hierarchy import linkage, dendrogram, cophenet
from scipy.spatial.distance import pdist, euclidean, cityblock, minkowski
from yellowbrick.cluster import SilhouetteVisualizer
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules


import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
========================================================================================================
(a) 1) Perform an exploratory data analysis (EDA) on the dataset and carry out all essential 
pre-processing steps to make the data suitable for Principal Component Analysis (PCA) and clustering. (7 marks)
========================================================================================================

df = pd.read_csv('Mobile_clustering.csv')
df.head()

print("Dataset shape",df.shape)
df.info()
display(df.describe())
print("============Missimg Values============")
print(df.isnull().sum())
print("============Duplicated Values=========")
df.duplicated().sum()
print("============unique values===========")
print(df.nunique())
print("===========constant columns=========")
print(df.columns[df.nunique()<=1].tolist())


plt.figure(figsize=(12,6))
sns.boxplot(data = df)
plt.xticks(rotation=45)
plt.title("Feature Distribution")
plt.show()

plt.figure(figsize=(22,10))
sns.heatmap(df.corr(), annot = True , cmap='coolwarm')
plt.title("Coprrelation heatmap")


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Handle missing values using median
imputer = SimpleImputer(strategy='median')
X = imputer.fit_transform(df)

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert into DataFrame
standardized = pd.DataFrame(X_scaled, columns=df.columns)

print(standardized.head())

========================================================================================================
Question (a)(2): Finding the minimum number of principal components required to retain at least 90% variance.
plt.show()
========================================================================================================

# Apply PCA
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# Calculate cumulative variance
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

# Find components required for 90% variance
n_components = np.argmax(cumulative_variance >= 0.90) + 1

print("Number of components required:", n_components)
print("Total variance retained:", cumulative_variance[n_components-1] * 100)


plt.figure(figsize=(8, 5))

plt.plot(range(1, len(cumulative_variance)+1), cumulative_variance, marker='o')

plt.axhline(y=0.90, color='red', linestyle='--')

plt.axvline(x=n_components, color='green', linestyle='--')

plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA - Cumulative Explained Variance")

plt.show()

========================================================================================================
Question (a)(3): Display the top 5 eigenvalues, eigenvectors and total variance explained.
========================================================================================================

eigenvalues = pca.explained_variance_[:5]
eigenvectors = pca.components_[:5]
total_variance = pca.explained_variance_ratio_[:5].sum()

print("Top 5 Eigenvalues:")
print(eigenvalues)

print("\nTop 5 Eigenvectors:")
print(eigenvectors)

print("\nTotal Variance Explained by Top 5 Components:",
      total_variance * 100, "%")


========================================================================================================
(b) Using PCA-reduced data that preserves 90% of the variance, identify the best number
of clusters for K-means and visualize the results using the SilhouetteVisualizer.
========================================================================================================
k_values = range(2, 9)

silhouette_scores = {}

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

for ax, k in zip(axes.ravel(), k_values):

    model = KMeans(n_clusters=k, random_state=42, n_init=10)

    visualizer = SilhouetteVisualizer(model, ax=ax)

    visualizer.fit(X_pca)

    silhouette_scores[k] = visualizer.silhouette_score_

    ax.set_title(f"K = {k}, Score = {visualizer.silhouette_score_:.3f}")

axes.ravel()[-1].axis("off")

plt.tight_layout()
plt.show()

best_k = max(silhouette_scores, key=silhouette_scores.get)

print("Silhouette Scores:", silhouette_scores)
print("Best number of clusters:", best_k)

========================================================================================================
(c) Apply K-means clustering using the appropriate number of clusters (k) on the PCA-reduced dataset. 
Append the resulting cluster labels to the standardized dataset and compute 
the mean values of each feature for each cluster.
========================================================================================================

kmeans_pca = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels = kmeans_pca.fit_predict(X_pca)
 # Append cluster labels to standardized dataset

standardized_with_clusters = standardized.copy()
standardized_with_clusters['Cluster'] = labels

#calculating cluster size
cluster_size = standardized_with_clusters['Cluster'].value_counts()
print(cluster_size)

#Calculating mean feature value for each cluster
cluster_mean = standardized_with_clusters.groupby('Cluster').mean()
print(cluster_mean)

#visualizing clusters
plt.figure(figsize=(12,10))
plt.scatter(X_pca[:,0],X_pca[:,1], c=labels, cmap='Set2', s=18)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("K-means Clustering with PCA")
plt.show()


K-means clustering was performed on PCA-reduced data using K = 2.

Some overlap is visible between the clusters, indicating that the data points are not completely separated.
========================================================================================================
For part (d), your lecturer is applying Hierarchical Agglomerative Clustering using 
five different linkage methods on the PCA-reduced dataset
========================================================================================================
#Linkage_methods

methods = ["single", "complete", "average", "centroid", "ward"]

# calculate pairwise distances
distances = pdist(X_pca, metric="euclidean")

#Creating subplots
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes_flat = axes.ravel()
results = []

for i, method in enumerate(methods):
    ax = axes_flat[i]
    z = linkage(X_pca, method=method, metric="euclidean")
    #calculating cophenetic correlation
    score, _ = cophenet(z, distances)
    results.append([method, score])

    #Draw dendrograms
    dendrogram(z, truncate_mode='lastp', p=20, show_leaf_counts=True, no_labels=True, ax=ax)
    ax.set_title(f"Dendrogram - {method.capitalize()}")
    ax.set_ylabel("Distance")

# Hide the unused 6th subplot
if len(axes_flat) > len(methods):
    axes_flat[-1].axis('off')

plt.tight_layout()
plt.show()

cophenetic_table = pd.DataFrame(results, columns=["Linkage_method", "Cophenetic_correlation"])
print(cophenetic_table.round(5))

Average Linkage achieved the highest coefficient of 0.36035, followed by Single Linkage (0.34473), 
making Average Linkage the best among the tested methods.

========================================================================================================
(e) Apply both K-Means and Agglomerative Clustering directly on the original standardized dataset 
(without PCA). Compare the performance of the two clustering methods.
========================================================================================================
# Create clustering models
models = {
    "K-Means": KMeans(n_clusters=best_k, random_state=42, n_init=20),
    "Agglomerative": AgglomerativeClustering(n_clusters=best_k, linkage="ward")
}

results = []

# Apply both algorithms
for name, model in models.items():

    labels = model.fit_predict(X_scaled)

    # Calculate evaluation metrics
    results.append({
        "Model": name,
        "Silhouette Score": silhouette_score(X_scaled, labels),
        "Calinski-Harabasz": calinski_harabasz_score(X_scaled, labels),
        "Davies-Bouldin": davies_bouldin_score(X_scaled, labels)
    })

# Display comparison
comparison = pd.DataFrame(results).set_index("Model")

display(comparison.round(4))

# Visualize comparison
comparison.plot(kind="bar", figsize=(12, 5))

plt.title("K-Means vs Agglomerative Clustering")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.show()

K-Means achieved a higher Silhouette Score (0.0834) than Agglomerative Clustering (0.0703), 
indicating slightly better cluster separation.

K-Means also achieved a higher Calinski-Harabasz Score (214.3314) and a lower Davies-Bouldin Score 
(3.1584), indicating better clustering performance.

Overall, K-Means performed better across all three evaluation metrics. However, 
the low Silhouette Scores indicate weak separation between clusters.
========================================================================================================
3 (a)
Load the basket_data.csv dataset and perform any required data cleaning or formatting. 
Apply the Apriori algorithm with a minimum support threshold of 10%, 
and display the association rules where the lift value is greater than 2.
========================================================================================================

#Loading dataset

basket = pd.read_csv('basket_data.csv')
basket.head()

transactions = basket.apply(
    lambda row:[str(x).strip() for x in row.dropna() if str(x).strip()],axis=1).tolist()

#converting transaction into boolean matrix
encoder = TransactionEncoder()
encoded_data = encoder.fit(transactions).transform(transactions)

basket_matrix = pd.DataFrame(encoded_data, columns=encoder.columns_)

# Display dataset information
print("Total transaction",len(transactions))
print("unique items", basket_matrix.shape[1])

#Apply apriori algorithem with correct relative support of 10%
frequent_items = apriori(basket_matrix, min_support = 0.10, use_colnames = True)

#generate association rule with lift >2
rules = association_rules(frequent_items, metric = "lift", min_threshold = 2.0)
rule_columns =  ["antecedents", "consequents", "support", "confidence", "lift"]
display(rules[
    ["antecedents", "consequents", "support", "confidence", "lift"]
])

print("Frequent Itemsets:", len(frequent_items))
print("Association Rules:", len(rules))


The minimum support threshold of 10% is relatively high. Apriori first identifies 
frequent itemsets and then generates association rules from them. With only 7 frequent itemsets, 
there may not be enough combinations to generate rules with lift ≥ 2.


frequent_03 = apriori(basket_matrix, min_support=0.03, use_colnames=True)

rules_03 = association_rules(
    frequent_03, metric="lift", min_threshold=2.0
).sort_values("lift", ascending=False)


display(rules_03[rule_columns].head(10))


At 3% minimum support, two association rules were identified between spaghetti and ground beef.

The support value of 0.0392 indicates that both items occur together in approximately 3.92% of all transactions.

The confidence of 22.51% indicates that customers who buy spaghetti also buy ground beef in 22.51% of cases.

The confidence of 39.89% indicates that customers who buy ground beef also buy spaghetti in 39.89% of cases.

Both rules have a lift of 2.29, indicating a positive association: these items are approximately 2.29 
times more likely to be purchased together than expected if their purchases were independent.

=============================================================================================
(b)
Using the Musical_Instruments_ratings.csv dataset, Build collaborative recommendation engine 
recommend the top 5 items to the specific user. Validate the model using 3-fold cross-validation and report RMSE.
=============================================================================================

ratings = pd.read_csv(
    'Musical_Instruments_ratings.csv',
    dtype={
        "UserID": "string",
        "ItemID": "string",
        "Rating": "float32",
        "Timestamp": "Int64"
    }

# Step 1: Install and import libraries
!pip install scikit-surprise

import pandas as pd
import numpy as np
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate

# Step 2: Load dataset
ratings = pd.read_csv('Musical_Instruments_ratings.csv')

# Step 3: Filter active users and popular items
user_counts = ratings['UserID'].value_counts()
item_counts = ratings['ItemID'].value_counts()

active_users = user_counts[user_counts >= 15].index
popular_items = item_counts[item_counts >= 20].index

ratings_model = ratings[
    ratings['UserID'].isin(active_users) &
    ratings['ItemID'].isin(popular_items)
].copy()

print("Filtered Dataset Shape:", ratings_model.shape)

# Step 4: Prepare data for recommendation model
reader = Reader(rating_scale=(1, 5))

data = Dataset.load_from_df(
    ratings_model[['UserID', 'ItemID', 'Rating']],
    reader
)

# Step 5: Build SVD collaborative filtering model
model = SVD(n_factors=16, n_epochs=8, random_state=42)

# Step 6: Perform 3-fold cross-validation
results = cross_validate(
    model, data, measures=['RMSE'], cv=3, verbose=True
)

print("\nMean 3-Fold RMSE:", round(results['test_rmse'].mean(), 4))

# Step 7: Train model on complete filtered dataset
trainset = data.build_full_trainset()
model.fit(trainset)

# Step 8: Recommend top 5 items to a specific user
user_id = ratings_model['UserID'].iloc[0]

rated_items = ratings_model[
    ratings_model['UserID'] == user_id
]['ItemID'].tolist()

unrated_items = [
    item for item in ratings_model['ItemID'].unique()
    if item not in rated_items
]

predictions = [
    (item, model.predict(user_id, item).est)
    for item in unrated_items
]

top_5 = sorted(
    predictions, key=lambda x: x[1], reverse=True
)[:5]

recommendations = pd.DataFrame(
    top_5, columns=['ItemID', 'Predicted Rating']
)

print("\nSelected User:", user_id)
print("\nTop 5 Recommended Items:")
display(recommendations)
```


```
# ==================== IMPORTS ====================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA

# ==================== LOAD DATASET ====================

df = pd.read_csv('/content/fetal_health.csv')

# Other options:
# pd.read_csv('file.csv', header=0)
# pd.read_csv('file.csv', sep=';')
# pd.read_csv('file.csv', usecols=['feature1', 'feature2'])
# pd.read_csv('file.csv', na_values=['?', 'NA', 'unknown'])


# ==================== EDA ====================

print("================ Dataset Head ================")
print(df.head())

# Other options:
# df.head(10)       -> First 10 rows
# df.tail()         -> Last 5 rows
# df.sample(5)      -> Random 5 rows

print("\n================ Dataset Shape ================")
print(df.shape)

# df.shape[0] -> Number of rows
# df.shape[1] -> Number of columns

print("\n================ Dataset Information ================")
df.info()

# Shows column names, data types and non-null counts.
# Other options:
# df.dtypes       -> Data types of each column
# df.columns      -> All column names
# df.describe()   -> Statistical summary
# df.describe().T -> Statistical summary, features as rows

print("\n================ Null Values Count ================")
print(df.isna().sum())

# Other options:
# df.isnull().sum()                  -> Same as isna()
# df.isna().sum().sum()              -> Total missing values
# (df.isna().mean() * 100)           -> Missing percentage
# df.notna().sum()                   -> Non-null count

print("\n================ Duplicate Rows ================")
print(df.duplicated().sum())

# Other options:
# df.duplicated(keep='first') -> Mark all duplicates except first
# df.duplicated(keep='last')  -> Mark all duplicates except last
# df.duplicated(keep=False)   -> Mark every occurrence of duplicates

# Check target class distribution
print("\n================ Target Distribution ================")
print(df['fetal_health'].value_counts())

# Percentage distribution
print(df['fetal_health'].value_counts(normalize=True) * 100)

# Other options:
# df['fetal_health'].value_counts().plot(kind='bar')
# sns.countplot(data=df, x='fetal_health')

# Remove Duplicate Rows
df = df.drop_duplicates()

# Other options:
# df.drop_duplicates(keep='first')
# df.drop_duplicates(keep='last')
# df.drop_duplicates(keep=False)
# df.drop_duplicates(subset=['feature1', 'feature2'])

print("\nShape after removing duplicates:", df.shape)


# ==================== VISUALIZATION ====================

# Boxplot (excluding target column)

plt.figure(figsize=(20, 10))

sns.boxplot(data=df.drop(columns=['fetal_health']))

# Other boxplot options:
# sns.boxplot(data=X, showfliers=False)    -> Hide outliers
# sns.boxplot(data=X, whis=1.5)            -> Whisker range
# sns.boxplot(data=X, orient='h')          -> Horizontal boxplot
# sns.boxplot(data=X, notch=True)          -> Notched boxplot
# sns.boxplot(data=X, width=0.5)

plt.xticks(rotation=45)
plt.title("Feature Distribution")
plt.show()


# ==================== CORRELATION HEATMAP ====================

plt.figure(figsize=(18, 10))

sns.heatmap(
    df.drop(columns=['fetal_health']).corr(),
    annot=True,
    cmap='coolwarm'
)

# Heatmap options:
# annot=True                  -> Display correlation values
# annot=False                 -> Hide correlation values
# cmap='viridis'              -> Different color map
# cmap='coolwarm'
# cmap='RdBu_r'
# fmt='.2f'                   -> Display 2 decimal places
# linewidths=0.5              -> Lines between cells
# vmin=-1, vmax=1             -> Fix color scale
# center=0                    -> Center color scale at zero
# mask=np.triu(np.ones_like(corr, dtype=bool))
#                             -> Hide upper triangle

plt.title("Correlation Matrix")
plt.show()

# Correlation methods:
# df.corr(method='pearson')   -> Linear correlation (default)
# df.corr(method='spearman')  -> Rank-based correlation
# df.corr(method='kendall')   -> Rank-based correlation


# ==================== PREPROCESSING ====================

# Separate features and target
X = df.drop('fetal_health', axis=1)

# y = df['fetal_health']  -> Target variable (for ML classification)

# Handle Missing Values

imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

# SimpleImputer strategies:
# strategy='mean'        -> Replace with column mean
# strategy='median'      -> Replace with column median
# strategy='most_frequent' -> Replace with most frequent value
# strategy='constant'    -> Replace with a fixed value
# fill_value=0            -> Used with strategy='constant'

# Other options:
# SimpleImputer(strategy='constant', fill_value=0)
# SimpleImputer(strategy='mean', add_indicator=True)
# SimpleImputer(strategy='median', keep_empty_features=True)

# Other missing value handling methods:
# df.dropna()                     -> Remove rows with missing values
# df.dropna(axis=1)               -> Remove columns with missing values
# df.fillna(0)                    -> Replace missing values with 0
# df.fillna(df.mean(numeric_only=True)) -> Replace using mean

# NOTE:
# If there are no missing values, imputation is not necessary.


# ==================== FEATURE SCALING ====================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

standardized = pd.DataFrame(
    X_scaled,
    columns=X.columns,
    index=X.index
)

print("\n================ Standardized Data ================")
print(standardized.head())

# StandardScaler:
# Mean = 0
# Standard deviation = 1
# Formula: z = (x - mean) / standard_deviation

# Other scaling options:

# MinMaxScaler:
# scaler = MinMaxScaler()
# X_scaled = scaler.fit_transform(X_imputed)
# Scales values usually between 0 and 1.
# Alternative: MinMaxScaler(feature_range=(-1, 1))

# RobustScaler:
# scaler = RobustScaler()
# X_scaled = scaler.fit_transform(X_imputed)
# Uses median and IQR. Less sensitive to outliers.

# Normalizer:
# from sklearn.preprocessing import Normalizer
# scaler = Normalizer(norm='l2')
# X_scaled = scaler.fit_transform(X_imputed)
# Scales each sample (row) to unit norm.

# StandardScaler options:
# StandardScaler(with_mean=True, with_std=True)
# with_mean=False -> Do not center data
# with_std=False  -> Do not scale to unit variance


# ==================== PCA ====================

# PCA on standardized data
pca = PCA()

X_pca = pca.fit_transform(X_scaled)

# PCA parameters:
# PCA(n_components=None) -> Keep all components (default)
# PCA(n_components=5)    -> Keep exactly 5 components
# PCA(n_components=0.90) -> Retain 90% variance
# PCA(n_components=0.95) -> Retain 95% variance
# PCA(n_components=0.99) -> Retain 99% variance
#
# Other PCA options:
# PCA(whiten=True)       -> Normalize component variances
# PCA(svd_solver='full') -> Full SVD solver
# PCA(svd_solver='randomized', random_state=42)
#                        -> Randomized SVD
# PCA(copy=True)         -> Preserve original input
# PCA(tol=0.0)           -> Solver tolerance
#
# NOTE:
# PCA(n_components=0.90) directly selects enough components
# to retain 90% variance (with a compatible solver).
# But use PCA() when you need all eigenvalues and
# the complete cumulative variance plot.


# ==================== CUMULATIVE EXPLAINED VARIANCE ====================

cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

# Find components required for 90% variance
n_components = np.argmax(cumulative_variance >= 0.90) + 1

print("\nNumber of eigenvectors needed to retain 90% variance:",
      n_components)

print("Variance Retained:",
      cumulative_variance[n_components - 1] * 100, "%")

# Other ways:
# np.argmax(cumulative_variance >= 0.95) + 1 -> 95% variance
# np.argmax(cumulative_variance >= 0.99) + 1 -> 99% variance

# Plot Cumulative Explained Variance

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker='o'
)

plt.axhline(y=0.90, color='red', linestyle='--')
plt.axvline(x=n_components, color='green', linestyle='--')

plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Explained Variance vs Number of Components")
plt.grid(True)
plt.show()


# ==================== TOP 5 EIGENVALUES AND EIGENVECTORS ====================

# Eigenvalues
eigenvalues = pca.explained_variance_[:5]

# Eigenvectors (principal axes)
eigenvectors = pca.components_[:5]

print("\n================ Top 5 Eigenvalues ================")
print(eigenvalues)

print("\n================ Top 5 Eigenvectors ================")

eigenvectors_df = pd.DataFrame(
    eigenvectors,
    columns=X.columns,
    index=['PC1', 'PC2', 'PC3', 'PC4', 'PC5']
)

print(eigenvectors_df)

# PCA attributes to remember:
# pca.components_              -> Eigenvectors / principal axes
# pca.explained_variance_      -> Eigenvalues
# pca.explained_variance_ratio_ -> Variance ratio of each component
# pca.n_components_            -> Number of selected components
# pca.mean_                    -> Mean of each original feature
# pca.singular_values_         -> Singular values
# pca.transform(X_scaled)      -> Transform existing data
# pca.inverse_transform(X_pca) -> Reconstruct original feature space

# Eigenvector signs can be positive or negative.
# A sign reversal does not change the principal direction.


# ==================== VARIANCE EXPLAINED BY TOP 5 COMPONENTS ====================

total_variance = pca.explained_variance_ratio_[:5].sum()

print("\nVariance Explained by Top 5 Components:")
print(total_variance * 100, "%")

# Other options:
# pca.explained_variance_ratio_[0] * 100 -> PC1 variance percentage
# pca.explained_variance_ratio_[:3].sum() * 100 -> Top 3 variance
# pca.explained_variance_ratio_.sum() * 100 -> Total variance


# ==================== IMPORTS ====================

from sklearn.cluster import KMeans
from yellowbrick.cluster import SilhouetteVisualizer

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# ==================== PCA DATA WITH 90% VARIANCE ====================

# X_pca and n_components are obtained from the previous PCA question.

# Retain only the principal components required for 90% variance
X_pca_90 = X_pca[:, :n_components]

# Alternative:
# pca = PCA(n_components=0.90)
# X_pca_90 = pca.fit_transform(X_scaled)

print("PCA reduced data shape:", X_pca_90.shape)


# ==================== K-MEANS CLUSTERING ====================

# Test different values of K
k_values = range(2, 11)

# Dictionary to store silhouette scores
silhouette_scores = {}

# Create subplots
fig, axes = plt.subplots(2, 5, figsize=(20, 10))

for ax, k in zip(axes.flatten(), k_values):

    # Create KMeans model
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    # Other KMeans parameters:

    # n_clusters=3       -> Number of clusters
    # init='k-means++'   -> Smart centroid initialization (default)
    # init='random'      -> Random centroid initialization
    # n_init=10          -> Run algorithm 10 times
    # n_init='auto'      -> Automatically select number of runs
    # max_iter=300       -> Maximum iterations per run
    # tol=0.0001         -> Convergence tolerance
    # random_state=42    -> Reproducible results
    # algorithm='lloyd' -> Standard K-Means algorithm
    # algorithm='elkan' -> Alternative, can be faster for some data
    # verbose=1          -> Display iteration information
    # copy_x=True        -> Preserve original input data

    # Create Silhouette Visualizer
    visualizer = SilhouetteVisualizer(
        model,
        colors='yellowbrick',
        ax=ax
    )

    # Other SilhouetteVisualizer parameters:
    # ax=ax                 -> Matplotlib subplot axis
    # colors='yellowbrick'  -> Yellowbrick color palette
    # colors='yellow'       -> Alternative color
    # is_fitted='auto'      -> Automatically detect fitted model
    # is_fitted=False       -> Fit model when visualizer.fit() is called
    # is_fitted=True        -> Use an already fitted model

    # Fit model and generate silhouette plot
    visualizer.fit(X_pca_90)

    # Store average silhouette score
    silhouette_scores[k] = visualizer.silhouette_score_

    ax.set_title(
        f'K={k}, Score={visualizer.silhouette_score_:.3f}'
    )

# Hide unused subplot (10th plot)
for ax in axes.flatten()[len(k_values):]:
    ax.set_visible(False)

plt.tight_layout()
plt.show()


# ==================== IDENTIFY OPTIMAL K ====================

# Print silhouette scores for every K
print("\n================ Silhouette Scores ================")

for k, score in silhouette_scores.items():
    print(f"K={k}: {score:.4f}")

# Find K with the highest silhouette score
best_k = max(silhouette_scores, key=silhouette_scores.get)

print("\nOptimal Number of Clusters:", best_k)

print("Highest Silhouette Score:",
      silhouette_scores[best_k])


# ==================== SILHOUETTE SCORE COMPARISON ====================

plt.figure(figsize=(10, 6))

plt.plot(
    list(silhouette_scores.keys()),
    list(silhouette_scores.values()),
    marker='o'
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score vs Number of Clusters")
plt.xticks(list(k_values))
plt.grid(True)
plt.show()


# ==================== FINAL K-MEANS MODEL ====================

# Fit final KMeans using the optimal K

final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

cluster_labels = final_model.fit_predict(X_pca_90)

print("\nFinal Cluster Labels:")
print(cluster_labels)

# Other useful KMeans attributes:
# final_model.labels_          -> Assigned cluster for each sample
# final_model.cluster_centers_ -> Cluster centroids
# final_model.inertia_         -> Within-cluster sum of squared distances
# final_model.n_iter_          -> Number of iterations used
# final_model.n_features_in_   -> Number of input features


#Elbow method to identify optimal K

inertia = {}

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_pca_90)

    inertia[k] = model.inertia_

plt.plot(inertia.keys(), inertia.values(), marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()


# ==================== IMPORTS ====================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist, squareform

from scipy.cluster.hierarchy import (
    linkage,
    dendrogram,
    cophenet,
    fcluster,
    inconsistent
)


# ==================== PCA WITH 90% VARIANCE ====================

# X_pca and n_components are obtained from the previous PCA question.

# Retain only components explaining 90% variance
X_pca_90 = X_pca[:, :n_components]

print("PCA reduced data shape:", X_pca_90.shape)

print("Variance retained:",
      pca.explained_variance_ratio_[:n_components].sum() * 100)


# ==================== LINKAGE METHODS ====================

methods = ['single', 'complete', 'average', 'centroid', 'ward']

# Other available linkage methods:
# 'single'    -> Minimum distance between two clusters
# 'complete'  -> Maximum distance between two clusters
# 'average'   -> Average distance between two clusters
# 'weighted'  -> Weighted average linkage (WPGMA)
# 'centroid'  -> Distance between cluster centroids
# 'median'    -> Median linkage (WPGMC)
# 'ward'      -> Minimizes increase in within-cluster variance


# ==================== DISTANCE CALCULATION ====================

distances = pdist(X_pca_90, metric='euclidean')

# pdist() calculates pairwise distances between observations.

# Other distance metrics:
# metric='euclidean'    -> Euclidean distance
# metric='cityblock'    -> Manhattan distance
# metric='cosine'       -> Cosine distance
# metric='correlation'  -> Correlation distance
# metric='minkowski'    -> Minkowski distance
# metric='chebyshev'    -> Chebyshev distance
# metric='sqeuclidean'  -> Squared Euclidean distance
#
# NOTE:
# Ward, centroid and median linkage require Euclidean distances
# for mathematically correct results.
# Therefore, retain Euclidean distance when using those methods.

# Other options:
# pdist(X_pca_90, metric='euclidean')
# pdist(X_pca_90, metric='cityblock')
#
# squareform(distances)
# Converts condensed distance vector into a square distance matrix.


# ==================== DENDROGRAM + CCC ====================

ccc_results = []

# Create 3 rows and 2 columns for 5 dendrograms
fig, axes = plt.subplots(3, 2, figsize=(20, 18))

for i, method in enumerate(methods):

    ax = axes.flatten()[i]

    # Hierarchical clustering
    Z = linkage(
        distances,
        method=method
    )

    # Other linkage() parameters:
    # method='single'               -> Select linkage method
    # metric='euclidean'            -> Distance metric, if input is observations
    # optimal_ordering=True         -> Reorder leaves for cleaner visualization
    #
    # Alternative:
    # Z = linkage(X_pca_90, method=method, metric='euclidean')
    #
    # NOTE: Since distances is already a condensed distance matrix,
    # the metric parameter is not required here.

    # Calculate Cophenetic Correlation Coefficient
    c, coph_dists = cophenet(Z, distances)

    # Store CCC results
    ccc_results.append({
        'Linkage Method': method,
        'Cophenetic Correlation Coefficient': c
    })

    # Generate dendrogram
    dendrogram(
        Z,
        truncate_mode='lastp',
        p=20,
        leaf_rotation=90,
        leaf_font_size=10,
        ax=ax
    )

    # Other dendrogram parameters:
    # truncate_mode=None       -> Display complete dendrogram
    # truncate_mode='lastp'    -> Display last p non-singleton merges
    # truncate_mode='level'    -> Display specified tree levels
    #
    # p=20                     -> Number of last non-singleton clusters
    # leaf_rotation=90         -> Rotate leaf labels
    # leaf_font_size=10        -> Leaf label font size
    # orientation='top'        -> Vertical dendrogram
    # orientation='left'       -> Horizontal dendrogram
    # show_leaf_counts=True   -> Show observation counts in leaves
    # show_contracted=True    -> Show contracted merge heights
    # color_threshold=...     -> Set cluster coloring threshold
    # distance_sort='ascending' -> Sort children by distance
    # count_sort='ascending'    -> Sort children by cluster size
    # no_labels=True          -> Hide leaf labels
    # optimal_ordering=True   -> Alternative option in linkage()

    ax.set_title(f'{method.capitalize()} Linkage (CCC={c:.4f})')
    ax.set_xlabel('Clusters')
    ax.set_ylabel('Distance')

# Hide unused sixth subplot
for ax in axes.flatten()[len(methods):]:
    ax.set_visible(False)

plt.tight_layout()
plt.show()


# ==================== CCC COMPARISON ====================

ccc_df = pd.DataFrame(ccc_results)

print("\n========== COPHENETIC CORRELATION COMPARISON ==========")
print(ccc_df)

# Sort results by CCC
ccc_df = ccc_df.sort_values(
    by='Cophenetic Correlation Coefficient',
    ascending=False
)

print("\n========== RANKED LINKAGE METHODS ==========")
print(ccc_df)


# ==================== IDENTIFY BEST LINKAGE METHOD ====================

best_method = ccc_df.loc[
    ccc_df['Cophenetic Correlation Coefficient'].idxmax()
]

print("\nBest Linkage Method:",
      best_method['Linkage Method'])

print("Highest CCC:",
      best_method['Cophenetic Correlation Coefficient'])


# ==================== OPTIONAL: CCC COMPARISON PLOT ====================

plt.figure(figsize=(10, 6))

plt.bar(
    ccc_df['Linkage Method'],
    ccc_df['Cophenetic Correlation Coefficient']
)

plt.xlabel("Linkage Method")
plt.ylabel("Cophenetic Correlation Coefficient")
plt.title("CCC Comparison of Linkage Methods")
plt.show()



# ==================== IMPORTS ====================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans


# ==================== PCA WITH 90% VARIANCE ====================

# X_pca and n_components are obtained from the previous PCA question.

# Retain only principal components explaining 90% variance
X_pca_90 = X_pca[:, :n_components]

print("PCA reduced data shape:", X_pca_90.shape)

# Alternative:
# pca = PCA(n_components=0.90)
# X_pca_90 = pca.fit_transform(X_scaled)


# ==================== K-MEANS CLUSTERING ====================

# Create KMeans model with 3 clusters

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Other KMeans parameters:

# n_clusters=3       -> Number of clusters
# init='k-means++'   -> Smart centroid initialization (default)
# init='random'      -> Random centroid initialization
# n_init=10          -> Number of different initializations
# n_init='auto'      -> Automatically choose initialization runs
# max_iter=300       -> Maximum iterations per run
# tol=0.0001         -> Convergence tolerance
# random_state=42    -> Reproducibility
# algorithm='lloyd'  -> Standard K-Means algorithm
# algorithm='elkan'  -> Alternative K-Means algorithm

# Fit model and get cluster labels
clusters = kmeans.fit_predict(X_pca_90)

# Other options:
# kmeans.fit(X_pca_90)       -> Train the model
# kmeans.predict(X_new)      -> Predict clusters for new data
# kmeans.fit_predict(X)      -> Fit and return cluster labels
#
# kmeans.labels_             -> Cluster label of each sample
# kmeans.cluster_centers_    -> Coordinates of cluster centroids
# kmeans.inertia_            -> Total WCSS of all clusters
# kmeans.n_iter_             -> Number of iterations performed
# kmeans.n_features_in_      -> Number of input features


# ==================== CALCULATE WCSS FOR EACH CLUSTER ====================

wcss = []
cluster_sizes = []
average_wcss = []

for i in range(3):

    # Select points belonging to current cluster
    cluster_points = X_pca_90[clusters == i]

    # Get centroid of current cluster
    centroid = kmeans.cluster_centers_[i]

    # Calculate WCSS
    cluster_wcss = np.sum((cluster_points - centroid) ** 2)

    # Store number of observations
    cluster_size = len(cluster_points)

    # Average squared distance per observation
    avg_wcss = cluster_wcss / cluster_size

    wcss.append(cluster_wcss)
    cluster_sizes.append(cluster_size)
    average_wcss.append(avg_wcss)

# Other WCSS calculation:
# cluster_wcss = np.sum(
#     np.sum((cluster_points - centroid)**2, axis=1)
# )
#
# Using Euclidean distance:
# cluster_wcss = np.sum(
#     np.linalg.norm(cluster_points - centroid, axis=1)**2
# )

# Total WCSS:
# kmeans.inertia_
#
# Total WCSS should equal the sum of individual cluster WCSS values.


# ==================== CREATE WCSS DATAFRAME ====================

wcss_df = pd.DataFrame({
    'Cluster': ['Cluster 0', 'Cluster 1', 'Cluster 2'],
    'Number of Samples': cluster_sizes,
    'WCSS': wcss,
    'Average WCSS': average_wcss
})

# Rank clusters based on WCSS
# Ascending: Lowest WCSS gets rank 1

wcss_df['Rank'] = (
    wcss_df['WCSS']
    .rank(method='min', ascending=True)
    .astype(int)
)

# Sort from lowest WCSS to highest WCSS
wcss_df.sort_values(
    by='WCSS',
    ascending=True,
    inplace=True
)

print("\n========== CLUSTER WCSS RANKING ==========")
print(wcss_df)

print("\nTotal WCSS:", kmeans.inertia_)

# Other sorting options:
# ascending=True  -> Lowest WCSS first (most compact first)
# ascending=False -> Highest WCSS first (largest dispersion first)
#
# Rank based on average WCSS instead:
# wcss_df.sort_values(by='Average WCSS', ascending=True)


# ==================== VISUALIZE CLUSTERS ====================

plt.figure(figsize=(12, 10))

plt.scatter(
    X_pca_90[:, 0],
    X_pca_90[:, 1],
    c=clusters,
    cmap='Set2',
    s=18,
    alpha=0.8
)

# Plot cluster centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    marker='X',
    s=200,
    c='red',
    label='Centroids'
)

# Scatter plot parameters:
# c=clusters       -> Color points based on cluster labels
# cmap='Set2'      -> Color palette
# cmap='viridis'   -> Alternative palette
# cmap='tab10'     -> Alternative palette
# s=18             -> Marker size
# alpha=0.8        -> Transparency
# marker='o'       -> Circle marker
# marker='s'       -> Square marker
# edgecolors='k'   -> Black marker edges

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("K-Means Clustering with PCA (3 Clusters)")
plt.legend()
plt.colorbar(label='Cluster')
plt.grid(True)
plt.show()


# ==================== OPTIONAL: CLUSTER SIZE COMPARISON ====================

plt.figure(figsize=(8, 5))

plt.bar(
    ['Cluster 0', 'Cluster 1', 'Cluster 2'],
    cluster_sizes
)

plt.xlabel("Cluster")
plt.ylabel("Number of Samples")
plt.title("Cluster Size Distribution")
plt.show()



# ==================== IMPORTS ====================

import pandas as pd
import numpy as np

from mlxtend.preprocessing import TransactionEncoder

from mlxtend.frequent_patterns import (
    apriori,
    association_rules,
    fpgrowth,
    fpmax
)


# ==================== LOAD DATASET ====================

basket = pd.read_csv('/content/bread_basket.csv')

print("================ Dataset Head ================")
print(basket.head())

print("\nDataset Shape:", basket.shape)
print("\nDataset Columns:", basket.columns.tolist())

# Other read_csv options:
# pd.read_csv('file.csv', sep=',')
# pd.read_csv('file.csv', header=0)
# pd.read_csv('file.csv', usecols=['Transaction', 'Item'])
# pd.read_csv('file.csv', na_values=['?', 'NA'])


# ==================== PREPROCESSING ====================

# IMPORTANT:
# Choose ONE of the following transaction conversion methods
# depending on the structure of your CSV file.


# METHOD 1: Each row represents one complete transaction
# (Your original solution)

transactions = basket.apply(
    lambda row: list(dict.fromkeys(
        str(x).strip()
        for x in row.dropna()
        if str(x).strip()
    )),
    axis=1
).tolist()

# Remove empty transactions
transactions = [t for t in transactions if t]


# METHOD 2: Multiple rows belong to the same transaction
# Use this if your dataset contains Transaction and Item columns.

# transactions = (
#     basket.dropna(subset=['Item'])
#     .assign(Item=lambda df: df['Item'].astype(str).str.strip())
#     .query("Item != ''")
#     .groupby('Transaction', sort=False)['Item']
#     .apply(lambda x: list(dict.fromkeys(x)))
#     .tolist()
# )

# NOTE:
# Transaction = Transaction ID
# Item        = Product purchased
# groupby() combines all items having the same transaction ID.


# Other preprocessing options:
# basket.isnull().sum()       -> Check missing values
# basket.dropna()             -> Remove rows containing nulls
# basket.drop_duplicates()    -> Remove duplicate rows
# basket['Item'].str.strip()  -> Remove extra spaces
# basket['Item'].str.lower()  -> Convert items to lowercase
#
# dict.fromkeys() removes duplicate items within a transaction
# because a transaction should indicate whether an item is present.


# Display transaction information

print("\n================ TRANSACTION INFORMATION ================")

print("Total Transactions:", len(transactions))

print("Sample Transactions:", transactions[:5])

print("Unique Items:",
      len(set(item for t in transactions for item in t)))


# ==================== TRANSACTION ENCODING ====================

# Convert transactions into Boolean one-hot encoded matrix

encoder = TransactionEncoder()

encoded_data = encoder.fit(transactions).transform(transactions)

basket_matrix = pd.DataFrame(
    encoded_data,
    columns=encoder.columns_
)

print("\n================ ENCODED TRANSACTION MATRIX ================")
print(basket_matrix.head())

print("Encoded Matrix Shape:", basket_matrix.shape)

# TransactionEncoder options:

# encoder.fit(transactions)
# Learns all unique items.

# encoder.transform(transactions)
# Converts transactions into Boolean array.

# encoder.fit_transform(transactions)
# Performs both operations together.

# encoder.columns_
# Returns all unique item names.

# encoder.inverse_transform(encoded_data)
# Converts Boolean matrix back to transactions.

# encoder.get_feature_names_out()
# Returns item column names.

# Other encoding option:
# encoded_data = encoder.fit_transform(transactions, sparse=True)
# Returns a sparse matrix to save memory.
#
# Then:
# from scipy.sparse import csr_matrix
# basket_matrix = pd.DataFrame.sparse.from_spmatrix(
#     encoded_data,
#     columns=encoder.columns_
# )

# Boolean representation:
# True  -> Item is present
# False -> Item is absent


# ==================== APRIORI ALGORITHM ====================

# Apply Apriori with minimum support of 10%

frequent_items = apriori(
    basket_matrix,
    min_support=0.10,
    use_colnames=True
)

print("\n================ FREQUENT ITEMSETS ================")
print(frequent_items)

# Other Apriori parameters:

# min_support=0.10  -> Minimum support of 10%
# min_support=0.05  -> Minimum support of 5%
# min_support=0.01  -> Minimum support of 1%
#
# use_colnames=True  -> Display item names instead of column indices
# use_colnames=False -> Display column indices
#
# max_len=2          -> Maximum 2 items per itemset
# max_len=3          -> Maximum 3 items per itemset
# max_len=None       -> No maximum length restriction
#
# verbose=1          -> Display execution information
# low_memory=True    -> Use memory-efficient iteration (slower)
# low_memory=False   -> Default implementation

# Example:
# frequent_items = apriori(
#     basket_matrix,
#     min_support=0.05,
#     use_colnames=True,
#     max_len=3,
#     low_memory=True
# )


# ==================== ASSOCIATION RULES ====================

# Generate association rules using Lift > 2

rules = association_rules(
    frequent_items,
    num_itemsets=len(transactions),
    metric='lift',
    min_threshold=2.0
)

# IMPORTANT:
# num_itemsets is explicitly supplied for compatibility with
# older mlxtend versions. It is optional in current versions.
#
# metric='lift'       -> Evaluate rules using Lift
# min_threshold=2.0   -> Minimum Lift threshold
#
# Other metric options:
# metric='confidence'  -> Use Confidence
# metric='support'     -> Use Support
# metric='leverage'    -> Use Leverage
# metric='conviction'  -> Use Conviction
# metric='zhangs_metric' -> Use Zhang's metric
#
# support_only=True   -> Calculate only support
# return_metrics=[...] -> Select metrics to return
#
# NOTE:
# The supported metrics can depend on the mlxtend version.


# ==================== FILTER RULES WITH LIFT > 2 ====================

# Explicitly filter strictly greater than 2

rules = rules[rules['lift'] > 2.0]

# Sort rules by Lift (highest first)

rules = rules.sort_values(
    by='lift',
    ascending=False
)

# Select required columns

rule_columns = [
    'antecedents',
    'consequents',
    'support',
    'confidence',
    'lift'
]

print("\n================ ASSOCIATION RULES (LIFT > 2) ================")

print(rules[rule_columns])

print("\nFrequent Itemsets:", len(frequent_items))
print("Association Rules with Lift > 2:", len(rules))


# ==================== OPTIONAL: ADDITIONAL METRICS ====================

# Generate rules using Confidence instead of Lift

# confidence_rules = association_rules(
#     frequent_items,
#     metric='confidence',
#     min_threshold=0.70
# )

# Other rule evaluation metrics:
#
# rules['support']       -> Frequency of combined itemsets
# rules['confidence']    -> Probability of consequent given antecedent
# rules['lift']          -> Strength of association
# rules['leverage']      -> Difference between observed and expected support
# rules['conviction']    -> Measure of rule dependency
# rules['zhangs_metric'] -> Measure of association and dissociation
# rules['jaccard']       -> Similarity between antecedent and consequent
# rules['certainty']     -> Certainty factor
# rules['kulczynski']    -> Average of two directional confidences


# ==================== OPTIONAL: LOWER SUPPORT THRESHOLD ====================

# Use this only if the question asks to experiment with
# a lower minimum support.

# frequent_03 = apriori(
#     basket_matrix,
#     min_support=0.03,
#     use_colnames=True
# )

# rules_03 = association_rules(
#     frequent_03,
#     num_itemsets=len(transactions),
#     metric='lift',
#     min_threshold=2.0
# )

# rules_03 = rules_03[
#     rules_03['lift'] > 2.0
# ].sort_values(by='lift', ascending=False)

# print("\nRules with 3% support and Lift > 2:")
# print(rules_03[rule_columns].head(10))


# ==================== OTHER ALGORITHMS ====================

# FP-Growth:
# frequent_items = fpgrowth(
#     basket_matrix,
#     min_support=0.10,
#     use_colnames=True
# )

# FP-Max:
# frequent_items = fpmax(
#     basket_matrix,
#     min_support=0.10,
#     use_colnames=True
# )

# Both can be used to find frequent itemsets.
# FP-Max returns only maximal frequent itemsets.

# collaborative filtering workflow and SVD implementation


# ==================== STEP 1: INSTALL AND IMPORT LIBRARIES ====================

# Run this in Google Colab if Surprise is not installed:
# !pip install scikit-surprise

import pandas as pd
import numpy as np

from surprise import Dataset, Reader, SVD, accuracy

from surprise.model_selection import (
    cross_validate,
    KFold,
    train_test_split
)


# ==================== STEP 2: LOAD DATASET ====================

ratings = pd.read_csv(
    '/content/BX-Book-Ratings.csv',
    sep=';',
    encoding='latin-1',
    dtype={'ISBN': str}
)

print("================ DATASET HEAD ================")
print(ratings.head())

print("\nDataset Shape:", ratings.shape)
print("\nDataset Information:")
ratings.info()

# Actual columns:
# User-ID      -> User identifier
# ISBN         -> Book identifier
# Book-Rating  -> Rating from 0 to 10

# Other read_csv options:
# sep=','               -> Comma-separated file
# sep=';'               -> Semicolon-separated file
# encoding='latin-1'    -> Encoding for Book-Crossing
# dtype={'ISBN': str}   -> Preserve ISBN as string
# usecols=[...]         -> Load selected columns


# ==================== STEP 3: PREPROCESSING ====================

# Remove missing values
ratings.dropna(
    subset=['User-ID', 'ISBN', 'Book-Rating'],
    inplace=True
)

# Remove extra spaces from ISBN
ratings['ISBN'] = ratings['ISBN'].astype(str).str.strip()

# Convert rating to numeric
ratings['Book-Rating'] = pd.to_numeric(
    ratings['Book-Rating'],
    errors='coerce'
)

ratings.dropna(
    subset=['Book-Rating'],
    inplace=True
)

# Remove invalid ratings
ratings = ratings[
    ratings['Book-Rating'].between(0, 10)
].copy()

# Store all user-book interactions before filtering zeros.
# Useful later to avoid recommending already-interacted books.
all_interactions = ratings.copy()

# Remove zero ratings because they represent implicit interactions,
# not explicit numerical ratings.
ratings = ratings[
    ratings['Book-Rating'] > 0
].copy()

# Other preprocessing options:
# ratings.isna().sum()                 -> Check missing values
# ratings.drop_duplicates()            -> Remove duplicate rows
# ratings['ISBN'].nunique()            -> Number of unique books
# ratings['User-ID'].nunique()         -> Number of unique users
# ratings['Book-Rating'].value_counts() -> Rating distribution
#
# ratings = ratings[ratings['Book-Rating'] != 0]
# Equivalent to removing implicit ratings.


# ==================== STEP 4: FILTER ACTIVE USERS AND POPULAR BOOKS ====================

# Count ratings by each user
user_counts = ratings['User-ID'].value_counts()

# Count ratings for each book
item_counts = ratings['ISBN'].value_counts()

# Keep users who rated at least 15 books
active_users = user_counts[
    user_counts >= 15
].index

# Keep books rated at least 20 times
popular_items = item_counts[
    item_counts >= 20
].index

# Filter dataset
ratings_model = ratings[
    ratings['User-ID'].isin(active_users) &
    ratings['ISBN'].isin(popular_items)
].copy()

print("\nFiltered Dataset Shape:", ratings_model.shape)

print("Unique Users:", ratings_model['User-ID'].nunique())
print("Unique Books:", ratings_model['ISBN'].nunique())

# Other filtering options:
# user_counts >= 5    -> Users with at least 5 ratings
# user_counts >= 10   -> Users with at least 10 ratings
# user_counts >= 20   -> Users with at least 20 ratings
#
# item_counts >= 10   -> Books with at least 10 ratings
# item_counts >= 50   -> Books with at least 50 ratings
#
# ratings_model.shape -> Number of rows and columns


# ==================== STEP 5: PREPARE DATA FOR SURPRISE ====================

# Book-Crossing explicit rating scale is 1 to 10

reader = Reader(rating_scale=(1, 10))

# Convert pandas DataFrame into Surprise Dataset

data = Dataset.load_from_df(
    ratings_model[['User-ID', 'ISBN', 'Book-Rating']],
    reader
)

# Reader parameters:
# rating_scale=(1, 10) -> Rating range 1 to 10
# rating_scale=(1, 5)  -> Rating range 1 to 5
#
# Dataset.load_from_df() requires exactly 3 columns:
# [User ID, Item ID, Rating] in this order.
#
# Column names themselves can be anything.
#
# Other options:
# Dataset.load_from_file() -> Load ratings from a text file
# Dataset.load_from_folds() -> Load predefined train/test folds


# ==================== STEP 6: BUILD SVD MODEL ====================

model = SVD(
    n_factors=16,
    n_epochs=8,
    random_state=42
)

# SVD PARAMETERS:

# n_factors=16       -> Number of latent factors
# n_epochs=8         -> Number of training iterations
# biased=True        -> Include user and item biases (default)
# biased=False       -> Unbiased matrix factorization
# init_mean=0        -> Mean of initial factor distribution
# init_std_dev=0.1   -> Standard deviation of initial factors
# lr_all=0.005       -> Learning rate for all parameters
# reg_all=0.02       -> Regularization for all parameters
# random_state=42    -> Reproducibility
# verbose=True       -> Display training information

# Other SVD variations:

# model = SVD(n_factors=50, n_epochs=20, random_state=42)
# model = SVD(n_factors=100, n_epochs=30, random_state=42)
# model = SVD(biased=False, n_factors=50)
# model = SVD(n_factors=32, lr_all=0.005, reg_all=0.02)


# ==================== STEP 7: CROSS VALIDATION ====================

# Perform 3-fold cross-validation

cv = KFold(
    n_splits=3,
    random_state=42,
    shuffle=True
)

results = cross_validate(
    model,
    data,
    measures=['rmse'],
    cv=cv,
    verbose=True
)

print("\nMean 3-Fold RMSE:",
      round(results['test_rmse'].mean(), 4))

# Other cross-validation options:

# cv=3  -> 3-fold cross-validation
# cv=5  -> 5-fold cross-validation
# cv=10 -> 10-fold cross-validation
#
# measures=['rmse']       -> RMSE evaluation
# measures=['mae']        -> MAE evaluation
# measures=['rmse','mae'] -> Both metrics
#
# return_train_measures=True -> Also calculate training scores
# n_jobs=-1                  -> Use available CPU cores

# Cross-validation result keys:
# results['test_rmse'] -> RMSE for every fold
# results['test_mae']  -> MAE for every fold
# results['fit_time']  -> Model training time
# results['test_time'] -> Prediction time


# ==================== STEP 8: TRAIN FINAL MODEL ====================

# Build trainset using the complete filtered dataset

trainset = data.build_full_trainset()

# Train SVD model

model.fit(trainset)

print("\nModel Training Completed")


# Other options:

# trainset.n_users -> Number of users in training set
# trainset.n_items -> Number of items in training set
# trainset.n_ratings -> Total number of ratings
#
# trainset.all_users() -> All inner user IDs
# trainset.all_items() -> All inner item IDs


# ==================== STEP 9: SELECT A SPECIFIC USER ====================

# Select a user from the filtered dataset

user_id = ratings_model['User-ID'].iloc[0]

# Alternative: Select the most active user
# user_id = ratings_model['User-ID'].value_counts().idxmax()

# Alternative: Manually specify the user
# user_id = 276729

print("\nSelected User ID:", user_id)


# ==================== STEP 10: FIND UNRATED BOOKS ====================

# Find all books already interacted with by this user
# Include both explicit and implicit interactions.

rated_items = set(
    all_interactions.loc[
        all_interactions['User-ID'] == user_id,
        'ISBN'
    ]
)

# Candidate books from the filtered model dataset
unrated_items = [
    item
    for item in ratings_model['ISBN'].unique()
    if item not in rated_items
]

print("Already Interacted Books:", len(rated_items))
print("Available Books to Recommend:", len(unrated_items))


# ==================== STEP 11: PREDICT RATINGS ====================

predictions = []

for item in unrated_items:

    # Predict rating for user and book
    prediction = model.predict(user_id, item)

    # Store book ISBN and predicted rating
    predictions.append(
        (item, prediction.est)
    )

# Other prediction attributes:
# prediction.uid -> User ID
# prediction.iid -> Item ID
# prediction.r_ui -> Actual rating (if available)
# prediction.est -> Estimated/predicted rating
# prediction.details -> Prediction details
#
# model.predict(user_id, item).est -> Predicted rating


# ==================== STEP 12: GET TOP 5 RECOMMENDATIONS ====================

# Sort predicted ratings in descending order

top_5 = sorted(
    predictions,
    key=lambda x: x[1],
    reverse=True
)[:5]

# Convert recommendations into DataFrame

recommendations = pd.DataFrame(
    top_5,
    columns=['ISBN', 'Predicted Rating']
)

print("\n================ TOP 5 BOOK RECOMMENDATIONS ================")
print(recommendations)


# ==================== OPTIONAL: DISPLAY BOOK TITLES ====================

# Load book metadata to convert ISBN into actual book titles.

# books = pd.read_csv(
#     '/content/BX-Books.csv',
#     sep=';',
#     encoding='latin-1',
#     usecols=['ISBN', 'Book-Title'],
#     dtype={'ISBN': str},
#     on_bad_lines='skip'
# )

# books = books.drop_duplicates(subset=['ISBN'])

# recommendations = recommendations.merge(
#     books,
#     on='ISBN',
#     how='left'
# )

# print("\nTop 5 Recommended Books:")
# print(recommendations[
#     ['ISBN', 'Book-Title', 'Predicted Rating']
# ])


# ==================== OPTIONAL: RMSE USING TRAIN/TEST SPLIT ====================

# Alternative to cross-validation

# trainset, testset = train_test_split(
#     data,
#     test_size=0.25,
#     random_state=42
# )

# model = SVD(n_factors=16, n_epochs=8, random_state=42)

# model.fit(trainset)

# predictions_test = model.test(testset)

# rmse = accuracy.rmse(predictions_test)

# print("Test RMSE:", rmse)

# Other evaluation:
# accuracy.mae(predictions_test) -> Mean Absolute Error
```