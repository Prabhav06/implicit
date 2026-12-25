# Personalised e-commerce recommendation engine
Python 3.12 in a fresh virtual environment

    python -m pip install -r requirements.txt
    python -m unittest
    python ranking.py
    python -m uvicorn api:app

Open http://127.0.0.1:8000/recommend/7?k=10 and try user 401 for cold start.
Optional experiment with [implicit](https://github.com/benfred/implicit) (MIT).
Install implicit, then run python ranking.py --als to replace SVD with CPU implicit ALS.
This optional path needs separate verification. The API runs the default SVD hybrid.
The simulator, scoring blend, evaluation and API here are separate work.

Assume all 240 items are known before day 0. Fit only on days 0–19. Views,
cart adds and purchases receive weights 1, 3 and 5. Sum repeats in a sparse matrix.
TF-IDF encodes category and brand. SVD finds co-interaction patterns. Combine
normalized factor score (45%), cosine similarity (50%) and popularity (5%).
Exclude seen products. New users get the popularity baseline.

Evaluate discovery on days 20–24 using unique unseen cart adds or purchases.
Skip users with no targets. Recall@10 measures the fraction recovered. NDCG@10
rewards high positions. Coverage measures the share of catalog shown across users.
Among 378 warm users content alone wins at 0.309 recall vs hybrid 0.301 and popular
0.064. The generator favors categories. All methods get 0.052 for 50 cold users.
Challenge the blend on licensed retail logs with a separate validation window before
choosing weights. Reconcile timestamps and item availability. Never infer sales lift
from offline metrics. A future user-randomized experiment could track conversion
with latency and returns as guardrails. At scale replace full sorting with candidates
and persist versioned models instead of training on startup.
