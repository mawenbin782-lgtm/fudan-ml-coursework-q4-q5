"""第 4、5 题的可复现实验。仅依赖 numpy、pandas 和 Python 标准库。"""
from __future__ import annotations

import argparse
import json
import math
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


RNG_SEED = 20261212


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def sse(y, pred):
    return float(np.sum((y - pred) ** 2))


def relative_l2_error(y, pred):
    return float(np.linalg.norm(y - pred) / np.linalg.norm(y))


def kfold_indices(n, folds=5, seed=RNG_SEED):
    idx = np.random.default_rng(seed).permutation(n)
    chunks = np.array_split(idx, folds)
    for i in range(folds):
        valid = chunks[i]
        train = np.concatenate([c for j, c in enumerate(chunks) if j != i])
        yield train, valid


def encode_q4(train, test):
    """前 30 列标准化，第 31 列药物做仅在训练集拟合的 one-hot。"""
    numeric_train = train.iloc[:, :30].to_numpy(float)
    numeric_test = test.iloc[:, :30].to_numpy(float)
    mu, sd = numeric_train.mean(axis=0), numeric_train.std(axis=0)
    sd[sd == 0] = 1.0
    categories = sorted(train.iloc[:, 30].astype(str).unique().tolist())
    category_to_i = {c: i for i, c in enumerate(categories)}

    def transform(numeric, cat_series):
        one_hot = np.zeros((len(numeric), len(categories)))
        for row, value in enumerate(cat_series.astype(str)):
            if value in category_to_i:
                one_hot[row, category_to_i[value]] = 1.0
        return np.hstack(((numeric - mu) / sd, one_hot))

    return transform(numeric_train, train.iloc[:, 30]), transform(numeric_test, test.iloc[:, 30])


class RandomRegressionForest:
    """小型随机森林：bootstrap + 随机特征 + CART 回归树。"""

    def __init__(self, n_trees=160, max_depth=6, min_leaf=5, seed=RNG_SEED):
        self.n_trees, self.max_depth, self.min_leaf, self.seed = n_trees, max_depth, min_leaf, seed

    def fit(self, X, y):
        self.rng = np.random.default_rng(self.seed)
        self.trees = []
        for _ in range(self.n_trees):
            sample = self.rng.integers(0, len(y), len(y))
            self.trees.append(self._build(X[sample], y[sample], 0))
        return self

    def _build(self, X, y, depth):
        node = {"value": float(y.mean())}
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or np.var(y) < 1e-10:
            return node
        best = None
        feature_count = max(1, int(math.sqrt(X.shape[1])))
        for feature in self.rng.choice(X.shape[1], feature_count, replace=False):
            values = np.unique(X[:, feature])
            if len(values) < 2:
                continue
            probs = np.linspace(0.1, 0.9, min(9, len(values)))
            for threshold in np.unique(np.quantile(values, probs)):
                left = X[:, feature] <= threshold
                nl, nr = int(left.sum()), int((~left).sum())
                if nl < self.min_leaf or nr < self.min_leaf:
                    continue
                score = np.var(y[left]) * nl + np.var(y[~left]) * nr
                if best is None or score < best[0]:
                    best = (score, feature, float(threshold), left)
        if best is None:
            return node
        _, feature, threshold, left = best
        node.update({"feature": feature, "threshold": threshold,
                     "left": self._build(X[left], y[left], depth + 1),
                     "right": self._build(X[~left], y[~left], depth + 1)})
        return node

    def _predict_tree(self, node, x):
        while "feature" in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["value"]

    def predict(self, X):
        return np.mean([[self._predict_tree(tree, x) for tree in self.trees] for x in X], axis=1)


class NumpyMLP:
    """带 Adam、早停和 L2 的一隐层 ReLU 回归网络。"""

    def __init__(self, hidden=48, epochs=1000, lr=0.01, l2=1e-3, seed=RNG_SEED):
        self.hidden, self.epochs, self.lr, self.l2, self.seed = hidden, epochs, lr, l2, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(y))
        split = max(1, int(len(y) * 0.15))
        val_idx, tr_idx = order[:split], order[split:]
        Xt, yt, Xv, yv = X[tr_idx], y[tr_idx], X[val_idx], y[val_idx]
        self.y_mean, self.y_std = float(yt.mean()), float(yt.std() or 1)
        yt0, yv0 = (yt - self.y_mean) / self.y_std, (yv - self.y_mean) / self.y_std
        d = X.shape[1]
        self.W1 = rng.normal(0, math.sqrt(2 / d), (d, self.hidden)); self.b1 = np.zeros(self.hidden)
        self.W2 = rng.normal(0, math.sqrt(2 / self.hidden), (self.hidden, 1)); self.b2 = np.zeros(1)
        params = [self.W1, self.b1, self.W2, self.b2]
        moments = [np.zeros_like(p) for p in params]; velocity = [np.zeros_like(p) for p in params]
        best, stale, best_state = float("inf"), 0, None
        for step in range(1, self.epochs + 1):
            h0 = Xt @ self.W1 + self.b1; h = np.maximum(h0, 0); out = (h @ self.W2 + self.b2).ravel()
            delta = 2 * (out - yt0)[:, None] / len(yt0)
            gW2 = h.T @ delta + self.l2 * self.W2; gb2 = delta.sum(axis=0)
            gh = delta @ self.W2.T; gh[h0 <= 0] = 0
            gW1 = Xt.T @ gh + self.l2 * self.W1; gb1 = gh.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
            for i, (p, g) in enumerate(zip(params, grads)):
                moments[i] = .9 * moments[i] + .1 * g
                velocity[i] = .999 * velocity[i] + .001 * (g * g)
                p -= self.lr * (moments[i] / (1 - .9 ** step)) / (np.sqrt(velocity[i] / (1 - .999 ** step)) + 1e-8)
            if step % 20 == 0:
                loss = mse(yv0, self._predict_scaled(Xv))
                if loss + 1e-6 < best:
                    best, stale = loss, 0
                    best_state = [p.copy() for p in params]
                else:
                    stale += 1
                    if stale >= 12:
                        break
        if best_state is not None:
            self.W1, self.b1, self.W2, self.b2 = best_state
        return self

    def _predict_scaled(self, X):
        return (np.maximum(X @ self.W1 + self.b1, 0) @ self.W2 + self.b2).ravel()

    def predict(self, X):
        return self._predict_scaled(X) * self.y_std + self.y_mean


class KernelRidgeRBF:
    def __init__(self, gamma=0.04, ridge=1.0):
        self.gamma, self.ridge = gamma, ridge

    def fit(self, X, y):
        self.X = X.copy(); self.y_mean = float(y.mean())
        K = self._kernel(X, X)
        self.alpha = np.linalg.solve(K + self.ridge * np.eye(len(X)), y - self.y_mean)
        return self

    def _kernel(self, A, B):
        aa = (A * A).sum(1)[:, None]; bb = (B * B).sum(1)[None, :]
        return np.exp(-self.gamma * np.maximum(aa + bb - 2 * A @ B.T, 0))

    def predict(self, X):
        return self._kernel(X, self.X) @ self.alpha + self.y_mean


def q4_experiment(xlsx_path):
    train = pd.read_excel(xlsx_path, sheet_name=0, header=None)
    test = pd.read_excel(xlsx_path, sheet_name=1, header=None)
    X_train, X_test = encode_q4(train.iloc[:, :31], test.iloc[:, :31])
    y_train, y_test = train.iloc[:, 31].to_numpy(float), test.iloc[:, 31].to_numpy(float)
    factories = {
        "集成学习：随机森林": lambda: RandomRegressionForest(),
        "神经网络：MLP": lambda: NumpyMLP(),
        "核方法：RBF 核岭回归": lambda: KernelRidgeRBF(),
    }
    result, predictions = {}, {}
    for name, factory in factories.items():
        cv = []
        for tri, vai in kfold_indices(len(y_train)):
            model = factory().fit(X_train[tri], y_train[tri])
            cv.append(mse(y_train[vai], model.predict(X_train[vai])))
        model = factory().fit(X_train, y_train)
        pred = model.predict(X_test); residual = y_test - pred
        predictions[name] = pred.tolist()
        result[name] = {
            "cv_mse_mean": float(np.mean(cv)), "cv_mse_std": float(np.std(cv, ddof=1)),
            "test_sse": sse(y_test, pred), "test_relative_l2_error": relative_l2_error(y_test, pred),
            "test_residual_mean": float(residual.mean()), "test_residual_variance": float(residual.var(ddof=1)),
            "test_mse": mse(y_test, pred),
        }
    return {"n_train": len(train), "n_test": len(test), "n_features_after_encoding": int(X_train.shape[1]),
            "models": result, "predictions": predictions}


def tokenize(text):
    return re.findall(r"[a-z]{2,}", text.lower())


def digamma(x):
    """无 scipy 时使用渐近展开的向量化 digamma。"""
    x = np.asarray(x, dtype=float).copy(); result = np.zeros_like(x)
    while np.any(x < 6):
        mask = x < 6; result[mask] -= 1 / x[mask]; x[mask] += 1
    inv = 1 / x; inv2 = inv * inv
    return result + np.log(x) - .5 * inv - inv2 * (1 / 12 - inv2 * (1 / 120 - inv2 / 252))


class VBMultinomialNB:
    """监督式 mean-field 变分贝叶斯多项式朴素贝叶斯。"""
    def __init__(self, alpha=0.5, prior=1.0):
        self.alpha, self.prior = alpha, prior

    def fit(self, X, y):
        self.classes = np.array(sorted(set(y)))
        n_classes, vocab = len(self.classes), X.shape[1]
        self.lambda_ = np.full((n_classes, vocab), self.alpha)
        self.gamma_ = np.full(n_classes, self.prior)
        for i, c in enumerate(self.classes):
            mask = y == c
            self.lambda_[i] += X[mask].sum(axis=0)
            self.gamma_[i] += mask.sum()
        # 标签已观察，坐标上式就是 mean-field 变分最优更新；ELBO 因而单步收敛。
        self.e_log_theta = digamma(self.lambda_) - digamma(self.lambda_.sum(axis=1))[:, None]
        self.e_log_pi = digamma(self.gamma_) - digamma(self.gamma_.sum())
        return self

    def predict(self, X):
        score = X @ self.e_log_theta.T + self.e_log_pi
        return self.classes[np.argmax(score, axis=1)]


def vectorize(train_docs, test_docs, min_df=2, max_features=5000):
    freq = Counter()
    for doc in train_docs:
        freq.update(set(tokenize(doc)))
    words = [w for w, n in freq.most_common() if n >= min_df][:max_features]
    vocab = {w: i for i, w in enumerate(words)}
    def transform(docs):
        X = np.zeros((len(docs), len(vocab)), dtype=np.float64)
        for i, doc in enumerate(docs):
            for word, count in Counter(tokenize(doc)).items():
                if word in vocab: X[i, vocab[word]] = count
        return X
    return transform(train_docs), transform(test_docs), vocab


def stratified_holdout(y, test_fraction=.2, seed=RNG_SEED):
    rng = np.random.default_rng(seed); train, test = [], []
    for c in sorted(set(y)):
        ids = np.where(y == c)[0]; rng.shuffle(ids); cut = max(1, int(len(ids) * test_fraction))
        test.extend(ids[:cut]); train.extend(ids[cut:])
    return np.array(train), np.array(test)


def classification_metrics(y, pred):
    tp = int(np.sum((y == 1) & (pred == 1))); tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1))); fn = int(np.sum((y == 1) & (pred == 0)))
    precision = tp / (tp + fp) if tp + fp else 0; recall = tp / (tp + fn) if tp + fn else 0
    return {"accuracy": float((tp + tn) / len(y)), "precision_spam": precision, "recall_spam": recall,
            "f1_spam": float(2 * precision * recall / (precision + recall)) if precision + recall else 0,
            "confusion_matrix": [[tn, fp], [fn, tp]]}


def q5_experiment(archive_path, work_dir):
    work_dir = Path(work_dir); data_dir = work_dir / "enron1"
    if not data_dir.exists():
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(work_dir, filter="data")
    docs, y = [], []
    for label, folder in [(0, "ham"), (1, "spam")]:
        for path in sorted((data_dir / folder).glob("*.txt")):
            docs.append(path.read_text(encoding="latin-1", errors="ignore")); y.append(label)
    y = np.array(y)
    tri, tei = stratified_holdout(y)
    train_docs, test_docs = [docs[i] for i in tri], [docs[i] for i in tei]
    Xtr, Xte, vocab = vectorize(train_docs, test_docs)
    # 参数选择只在训练集的 5 折验证完成，保留测试集到最终一次评估。
    candidates, scores = [0.1, 0.5, 1.0], {}
    for alpha in candidates:
        fold_scores = []
        for ftri, fvi in kfold_indices(len(tri), seed=RNG_SEED + 7):
            mdl = VBMultinomialNB(alpha=alpha).fit(Xtr[ftri], y[tri][ftri])
            fold_scores.append(classification_metrics(y[tri][fvi], mdl.predict(Xtr[fvi]))["f1_spam"])
        scores[str(alpha)] = [float(x) for x in fold_scores]
    best_alpha = max(candidates, key=lambda a: float(np.mean(scores[str(a)])))
    model = VBMultinomialNB(alpha=best_alpha).fit(Xtr, y[tri]); pred = model.predict(Xte)
    metrics = classification_metrics(y[tei], pred)
    return {"n_total": len(docs), "n_train": len(tri), "n_test": len(tei), "vocabulary_size": len(vocab),
            "best_alpha": best_alpha, "validation_f1_by_alpha": scores, "test_metrics": metrics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--q4-xlsx", required=True)
    parser.add_argument("--q5-archive", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = {"q4": q4_experiment(args.q4_xlsx), "q5": q5_experiment(args.q5_archive, args.work_dir)}
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
