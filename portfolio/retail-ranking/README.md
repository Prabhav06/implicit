# Personalised e-commerce recommendation engine
Python 3.12 in a fresh virtual environment

    python -m pip install -r requirements.txt
    python -m unittest
    python ranking.py
    python -m uvicorn api:app

Open http://127.0.0.1:8000/recommend/7?k=10 and try user 401 for cold start.
Optional experiment with [implicit](https://github.com/benfred/implicit) (MIT).
Install implicit, then run python ranking.py --als to replace SVD with CPU implicit ALS.
See results.json for the ALS benchmark. The API runs the default SVD hybrid.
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

## Ranking experiments
Run python experiments.py to regenerate results.json. With 400 simulated requests the in-process reranker took 1.16 ms at p95 on the test host, excluding HTTP and training. Use one BLAS and OpenMP thread for comparison.

* Fit SVD on days 0–14. Train LightGBM LambdaRank on groups of 50 candidates with relevance from days 15–19. Refit candidate generation through day 19. Score days 20–24 once. Warm Recall@10 was .302 against .301 for the fixed blend, .305 for implicit ALS and .309 for content alone. A more complex model did not win.
* Historical transfer check with GroupLens MovieLens via rdatasets dslabs. Split globally at the 80th timestamp percentile. Restrict to the 7,356 previously rated movies, leaving 95,864 events. Treat ratings of 4+ as positive, lower ratings as weak interactions and genres as content. Only 22 warm users had eligible targets. Popularity (.053 recall) beat ALS (.041). All 124 cold users get popularity. No retail lift can be inferred.
* For licensed Retailrocket events.csv call experiments.retailrocket(path, cutoff_ms). The top 2,000 training items bound the experiment. Only popularity and ALS are evaluated because events lack product descriptions. Tested on a fixture only.

## Local API and proposed A/B test
From this folder run docker build -t retail-demo . followed by docker run --rm -p 127.0.0.1:8000:8000 retail-demo.
GET /experiment/12 assigns a stable arm by user. Before a live test, freeze a sample size from baseline conversion and minimum detectable effect, randomise eligible users 50/50, log first exposure and compare seven-day purchase conversion per assigned user. Check allocation balance, returns and p95 latency. Report a confidence interval after all windows mature. The demo persists no logs and has no live traffic.
