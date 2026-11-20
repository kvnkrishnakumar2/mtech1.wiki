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