from fastapi import FastAPI, Query
from ranking import Engine, demo

app = FastAPI(title='Synthetic retail demo')
engine = Engine(*demo())


@app.get('/recommend/{user_id}')
def recommend(user_id: int, k: int = Query(10, ge=1, le=50)):
    return {'strategy': 'hybrid' if user_id in engine.users else 'popular',
            'items': engine.recommend(user_id, k)}


@app.get('/experiment/{user_id}')
def experiment(user_id: int, k: int = Query(10, ge=1, le=50)):
    from hashlib import sha256
    assignment = sha256(f'ranking-v1:{user_id}'.encode()).digest()[0] % 2
    mode = ('popular','hybrid')[assignment]
    return dict(arm=mode, cold=user_id not in engine.users,
                items=engine.recommend(user_id,k,mode))
