import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class RestaurantRecommender:
    def fit(self, ratings):
        self.global_mean = ratings["rating"].mean()
        self.matrix = ratings.pivot(index="user_id", columns="restaurant_id", values="rating").sort_index(axis=1)
        self.users = {user: i for i, user in enumerate(self.matrix.index)}
        self.restaurants = {restaurant: i for i, restaurant in enumerate(self.matrix.columns)}
        self.means = self.matrix.mean(axis=1).to_numpy()
        self.rated = self.matrix.notna().to_numpy()
        self.centred = self.matrix.sub(self.means, axis=0).fillna(0).to_numpy()
        self.similarity = cosine_similarity(self.centred.T)
        return self

    def predict(self, user, restaurant):
        row = self.users.get(user)
        if row is None:
            return float(self.global_mean)
        column = self.restaurants.get(restaurant)
        if column is None:
            return float(self.means[row])
        similarity = self.similarity[column]
        candidates = np.flatnonzero(self.rated[row] & (similarity > 0))
        candidates = candidates[candidates != column]
        if len(candidates) == 0:
            return float(self.means[row])
        order = np.lexsort((candidates, -similarity[candidates]))
        neighbors = candidates[order[:10]]
        weights = similarity[neighbors]
        return float(self.means[row] + weights @ self.centred[row, neighbors] / np.abs(weights).sum())

    def recommend(self, user, limit=5):
        row = self.users.get(user)
        scores = [(int(restaurant), round(self.predict(user, restaurant), 6))
                  for restaurant, column in self.restaurants.items() if row is None or not self.rated[row, column]]
        return sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:limit]
