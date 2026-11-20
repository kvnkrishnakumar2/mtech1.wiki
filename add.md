```
A. EDA and preprocessing
df = pd.read_csv('data.csv')df.head()df.shapedf.info()df.describe()df.isnull().sum()df.duplicated().sum()df = df.drop_duplicates()X = df.drop('activity', axis=1)X_imputed = SimpleImputer(strategy='median').fit_transform(X)X_scaled = StandardScaler().fit_transform(X_imputed)



B. PCA
pca = PCA(n_components=0.90)X_pca = pca.fit_transform(X_scaled)print(pca.explained_variance_)print(pca.components_[:5])print(pca.explained_variance_ratio_)print(np.cumsum(pca.explained_variance_ratio_))



C. K-Means
for k in range(2, 10):    model = KMeans(n_clusters=k, random_state=42, n_init=10)    labels = model.fit_predict(X_pca)    print(k, silhouette_score(X_pca, labels))kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)labels = kmeans.fit_predict(X_pca)print(kmeans.inertia_)



D. DBSCAN
dbscan = DBSCAN(eps=0.5, min_samples=5)labels = dbscan.fit_predict(X_scaled)print(np.unique(labels))print(list(labels).count(-1))



E. Apriori
transactions = []for row in df.values:    items = [str(item) for item in row if pd.notna(item)]    transactions.append(items)te = TransactionEncoder()arr = te.fit(transactions).transform(transactions)basket_encoded = pd.DataFrame(arr, columns=te.columns_)freq = apriori(basket_encoded, min_support=0.10, use_colnames=True)rules = association_rules(freq, metric='lift', min_threshold=2)



F. Popularity-based recommendation
item_count = df.groupby('ItemID')['Rating'].count()item_mean = df.groupby('ItemID')['Rating'].mean()popularity = pd.DataFrame({    'Rating_Count': item_count,    'Average_Rating': item_mean})print(popularity.sort_values('Rating_Count', ascending=False).head(5))



G. Collaborative filtering — SVD
reader = Reader(rating_scale=(1, 5))data = Dataset.load_from_df(df[['UserID', 'ItemID', 'Rating']], reader)model = SVD(random_state=42)results = cross_validate(model, data, measures=['RMSE'], cv=3)print(results['test_rmse'].mean())trainset = data.build_full_trainset()model.fit(trainset)rated_items = df[df['UserID'] == user_id]['ItemID'].unique()unrated_items = [i for i in df['ItemID'].unique() if i not in rated_items]predictions = [model.predict(user_id, i) for i in unrated_items]top5 = sorted(predictions, key=lambda x: x.est, reverse=True)[:5]




10. Important exam mistakes to avoid
Mistake	Correct approach
Using activity for clustering	Exclude it from X
Performing PCA before scaling	Impute, scale, then PCA
Writing StandardScaler.fit_transform(X)	Use StandardScaler().fit_transform(X)
Writing KMeans(5)	Use KMeans(n_clusters=5)
Using kmeans.inertia_ as silhouette score	Use silhouette_score(X, labels)
Counting DBSCAN noise as a cluster	Exclude label -1
Passing numeric scaled data to Apriori	Encode transaction items first
Using only average rating for popularity	Follow the question's definition of popularity
Calculating RMSE on training ratings	Evaluate on held-out test data or cross-validation
Recommending already-rated items	Filter them out before ranking

One crucial distinction: You have three different types of input data in these questions:
- Numerical feature data → EDA, imputation, scaling, PCA, K-Means and DBSCAN.
- Transaction/item data → Apriori.
- User-item-rating data → Popularity-based recommendations and collaborative filtering.
Do not try to apply one preprocessing pipeline to all three. Each has a different data structure and purpose.
```