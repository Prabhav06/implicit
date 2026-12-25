from fastapi import FastAPI, Query
from ranking import Engine, demo

app = FastAPI(title='Synthetic retail demo')
engine = Engine(*demo())


@app.get('/recommend/{user_id}')
def recommend(user_id: int, k: int = Query(10, ge=1, le=50)):
    return {'strategy': 'hybrid' if user_id in engine.users else 'popular',
            'items': engine.recommend(user_id, k)}
