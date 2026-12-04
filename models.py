import numpy as np
from scipy.special import expit


class Neighbors:
    def __init__(self, classification, k):
        self.classification = classification
        self.k = k

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict(self, X):
        averages = []
        for row in X:
            distance = np.sum((self.X - row) ** 2, axis=1)
            indices = np.argsort(distance, kind="stable")[:self.k]
            averages.append(self.y[indices].mean())
        averages = np.array(averages)
        return (averages > 0.5).astype(int) if self.classification else averages


class Linear:
    def __init__(self, classification):
        self.classification = classification

    def fit(self, X, y):
        design = np.column_stack([np.ones(len(X)), X])
        if not self.classification:
            self.coef = np.linalg.lstsq(design, y, rcond=None)[0]
            return self
        penalty = np.eye(design.shape[1])
        penalty[0, 0] = 0
        self.coef = np.zeros(design.shape[1])
        for _ in range(100):
            p = expit(design @ self.coef)
            gradient = design.T @ (p - y) + penalty @ self.coef
            hessian = (design.T * (p * (1 - p))) @ design + penalty
            step = np.linalg.solve(hessian, gradient)
            self.coef -= step
            if np.max(abs(step)) < 1e-8:
                break
        return self

    def predict(self, X):
        score = self.coef[0] + X @ self.coef[1:]
        return (score > 0).astype(int) if self.classification else score


class Tree:
    def __init__(self, depth, rng=None, subset=False):
        self.depth, self.rng, self.subset = depth, rng, subset

    def fit(self, X, y):
        self.root = self._grow(X, y, self.depth)
        return self

    def _grow(self, X, y, depth):
        mean = y.mean()
        if depth == 0 or np.all(y == y[0]):
            return mean
        features = np.arange(X.shape[1])
        if self.subset:
            features = self.rng.choice(features, int(np.sqrt(len(features))), replace=False)
        best_gain, split = 0., None
        for j in features:
            order = np.argsort(X[:, j])
            values = X[order, j]
            cuts = np.flatnonzero(np.diff(values) > 0) + 1
            if not len(cuts):
                continue
            sums = np.cumsum(y[order] - mean)[cuts - 1]
            gains = sums**2 * len(y) / (cuts * (len(y) - cuts))
            i = gains.argmax()
            if gains[i] > best_gain:
                best_gain = gains[i]
                k = cuts[i]
                split = j, (values[k-1] + values[k]) / 2
        if split is None:
            return mean
        j, threshold = split
        left = X[:, j] <= threshold
        return j, threshold, self._grow(X[left], y[left], depth-1), self._grow(X[~left], y[~left], depth-1)

    def predict(self, X):
        result = []
        for row in X:
            node = self.root
            while isinstance(node, tuple):
                j, threshold, left, right = node
                node = left if row[j] <= threshold else right
            result.append(node)
        return np.array(result)


class Forest:
    def __init__(self, depth, classification, size=25):
        self.depth, self.classification, self.size = depth, classification, size

    def fit(self, X, y):
        rng = np.random.default_rng(42)
        self.trees = []
        for _ in range(self.size):
            rows = rng.integers(len(y), size=len(y))
            self.trees.append(Tree(self.depth, rng, True).fit(X[rows], y[rows]))
        return self

    def predict(self, X):
        return np.mean([tree.predict(X) for tree in self.trees], axis=0)


class Boost:
    def __init__(self, depth, classification, size=50, rate=0.1):
        self.depth, self.classification = depth, classification
        self.size, self.rate = size, rate

    def fit(self, X, y):
        p = y.mean()
        self.initial = np.log(p / (1-p)) if self.classification else p
        score = np.full(len(y), self.initial)
        self.trees = []
        for _ in range(self.size):
            residual = y - (expit(score) if self.classification else score)
            tree = Tree(self.depth).fit(X, residual)
            score += self.rate * tree.predict(X)
            self.trees.append(tree)
        return self

    def predict(self, X):
        score = self.initial + self.rate * sum(tree.predict(X) for tree in self.trees)
        return expit(score) if self.classification else score
