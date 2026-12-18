import numpy as np
from kmeans import KMeans
X_1 = np.random.multivariate_normal(
    (2, 2),
    ((1, 0), (0, 1)),
    size = 200
)

X_2 = np.random.multivariate_normal(
    (8, 3),
    ((1, 0), (0, 1)),
    size = 200
)

X_3 = np.random.multivariate_normal(
    (3, 6),
    ((1, 0), (0, 1)),
    size = 200
)

X = np.concatenate([X_1, X_2, X_3], axis=0)

for i in range(5):
    model = KMeans(K = 3)
    model.fit(X)
    labels = model.assign_labels(X)
    sse = np.sum((X - model.centroids[labels]) ** 2)

    print("Run:", i + 1)
    print(model.centroids)
    print("SSE:", sse)



