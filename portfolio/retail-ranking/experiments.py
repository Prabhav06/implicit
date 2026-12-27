"""Time-separated candidate scoring with a learned second stage."""
from collections import defaultdict
from time import perf_counter
import json
import numpy as np
from lightgbm import LGBMRanker
from ranking import Engine, demo, evaluate, scale


def features(engine, u):
    r = engine.users[u]
    cf = scale(engine.left[r] @ engine.right)
    sim = (engine.items @ engine.profiles[r].T).toarray().ravel()
    return np.column_stack([cf, sim, engine.pop])


def train_ranker(catalog, events, start=15, end=20):
    past = Engine(catalog, events, start)
    targets = defaultdict(set)
    for t,u,i,w in events:
        if start <= t < end and w >= 3 and u in past.users:
            targets[u].add(i)
    x, y, groups = [], [], []
    for u,truth in targets.items():
        ids = past.recommend(u, 50)
        labels = [int(i in truth) for i in ids]
        if 0 < sum(labels) < len(ids):
            x.extend(features(past,u)[[past.idx[i] for i in ids]])
            y.extend(labels)
            groups.append(len(ids))
    if not groups:
        raise ValueError('No usable training groups')
    ranker = LGBMRanker(n_estimators=25,num_leaves=7,n_jobs=1,random_state=42,verbosity=-1)
    ranker.fit(np.asarray(x),y,group=groups)
    return ranker.booster_


class Reranked(Engine):
    def recommend(self,u,k=10,mode='hybrid'):
        if u not in self.users or mode != 'learned':
            return super().recommend(u,k,'popular' if mode == 'learned' else mode)
        ids = super().recommend(u,max(50,k))
        if not ids:
            return []
        scores = self.ranker.predict(features(self,u)[[self.idx[i] for i in ids]],num_threads=1)
        return [ids[i] for i in np.argsort(-scores,kind='stable')[:k]]


def movielens():
    import rdatasets
    data = rdatasets.data('dslabs','movielens')
    cutoff = int(data.timestamp.quantile(.8))
    # Restrict catalog to movies already rated before the time split.
    catalog = data[data.timestamp < cutoff].set_index('movieId').genres.to_dict()
    events = [(t,u,i,5 if r >= 4 else 1) for t,u,i,r in
              data[['timestamp','userId','movieId','rating']].itertuples(index=False,name=None)
              if i in catalog]
    return catalog,events,cutoff


def retailrocket(events_path, cutoff):
    """Bounded Retailrocket experiment. Provide a cutoff in Unix milliseconds."""
    import pandas as pd
    df = pd.read_csv(events_path,usecols=['timestamp','visitorid','itemid','event'])
    train = df[df.timestamp < cutoff]
    top = train.itemid.value_counts().head(2000).index
    df = df[df.itemid.isin(top)]
    weights = {'view':1,'addtocart':3,'transaction':5}
    events = [(t,u,i,weights[w]) for t,u,i,w in
              df[['timestamp','visitorid','itemid','event']].itertuples(index=False,name=None)]
    # No product metadata in events.csv. Only evaluate CF and popularity.
    engine = Engine({i:'item' for i in top},events,cutoff,als=True)
    return evaluate(engine,events,cutoff,modes=['popular','factors'])


def run():
    catalog, events = demo()
    engine = Reranked(catalog,events)
    engine.ranker = train_ranker(catalog,events)
    report = {'synthetic_lambdarank': evaluate(engine,events,modes=['learned']),
              'synthetic_als': evaluate(Engine(catalog,events,als=True),events,modes=['factors'])}
    times = []
    for u in range(400):
        start = perf_counter()
        engine.recommend(u,10,'learned')
        times.append(1000*(perf_counter()-start))
    report['synthetic_reranking_ms'] = dict(requests=400,p50=np.median(times),p95=np.percentile(times,95))
    catalog,events,cutoff = movielens()
    report['movielens'] = dict(items=len(catalog),events=len(events),cutoff=cutoff,
        **evaluate(Engine(catalog,events,cutoff,als=True),events,cutoff))
    return report


if __name__ == '__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
