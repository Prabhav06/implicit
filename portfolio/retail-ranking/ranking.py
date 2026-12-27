"""Offline next-product discovery with a frozen catalog and global time cutoff."""
import json
import sys
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def demo():
    rng = np.random.default_rng(42)
    catalog = {i: f'category{i%12} brand{i%7}' for i in range(240)}
    events = []
    for u in range(450):
        preferred = rng.choice(12, 2, replace=False)
        for day in range(0 if u < 400 else 20, 25):
            category = rng.choice(preferred) if rng.random() < .85 else rng.integers(12)
            item = int(category + 12*rng.integers(20))
            events.append((day, u, item, int(rng.choice([1, 3, 5]))))
    return catalog, events


def scale(v):
    return (v-v.min())/max(float(np.ptp(v)), 1e-10)


class Engine:
    def __init__(self, catalog, events, cutoff=20, als=False):
        self.ids = list(catalog)
        self.idx = {v: i for i, v in enumerate(self.ids)}
        train = [(u, self.idx[i], w) for t, u, i, w in events if t < cutoff]
        self.users = {u: j for j, u in enumerate(sorted({u for u, _, _ in train}))}
        if min(len(self.users), len(catalog)) < 3:
            raise ValueError('Need three users and items')
        rows, cols, weights = zip(*[(self.users[u], i, w) for u, i, w in train])
        self.mat = csr_matrix((weights, (rows, cols)), shape=(len(self.users), len(catalog)),
                              dtype=np.float32)
        self.pop = scale(np.asarray(self.mat.sum(axis=0)).ravel())
        self.items = TfidfVectorizer().fit_transform(catalog.values())
        self.profiles = normalize(self.mat @ self.items)
        dims = min(24, min(self.mat.shape)-1)
        if als:
            from implicit.als import AlternatingLeastSquares
            model = AlternatingLeastSquares(factors=dims, random_state=42, use_gpu=False)
            model.fit(self.mat, show_progress=False)
            self.left, self.right = model.user_factors, model.item_factors.T
        else:
            model = TruncatedSVD(n_components=dims, random_state=42)
            self.left = model.fit_transform(self.mat)
            self.right = model.components_

    def seen(self, u):
        return {self.ids[i] for i in self.mat[self.users[u]].indices} if u in self.users else set()

    def recommend(self, u, k=10, mode='hybrid'):
        if mode not in ('popular', 'content', 'factors', 'hybrid') or k < 1:
            raise ValueError('Invalid mode or k')
        scores = self.pop.copy()
        if u in self.users:
            r = self.users[u]
            if mode != 'popular':
                cf = scale(self.left[r] @ self.right)
                content = (self.items @ self.profiles[r].T).toarray().ravel()
                scores = {'content': content, 'factors': cf,
                          'hybrid': .45*cf + .5*content + .05*self.pop}[mode]
            scores[self.mat[r].indices] = -np.inf
        return [self.ids[i] for i in np.argsort(-scores, kind='stable')[:k] if np.isfinite(scores[i])]


def evaluate(engine, events, cutoff=20, k=10, modes=('popular','content','factors','hybrid')):
    targets = defaultdict(set)
    for day, u, item, weight in events:
        if day >= cutoff and weight >= 3 and item in engine.idx:
            targets[u].add(item)
    results = {}
    for mode in modes:
        out = {}
        for cohort in ('warm', 'cold'):
            scores, covered = [], set()
            for u, items in targets.items():
                if (u in engine.users) != (cohort == 'warm'):
                    continue
                truth = items - engine.seen(u)
                if not truth:
                    continue
                recs = engine.recommend(u, k, mode)
                covered.update(recs)
                hits = np.array([i in truth for i in recs])
                discounts = 1/np.log2(np.arange(k)+2)
                scores.append([hits.sum()/len(truth),
                               hits @ discounts[:len(hits)] / discounts[:len(truth)].sum()])
            if scores:
                recall, ndcg = np.mean(scores, axis=0)
                out[cohort] = dict(users=len(scores), recall=recall, ndcg=ndcg,
                                   coverage=len(covered)/len(engine.ids))
        results[mode] = out
    return dict(k=k, models=results)


if __name__ == '__main__':
    catalog, events = demo()
    print(json.dumps(dict(source='synthetic', **evaluate(Engine(catalog, events, als='--als' in sys.argv),
                                                        events)), indent=2))
