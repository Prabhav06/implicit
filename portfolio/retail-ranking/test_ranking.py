import unittest
from fastapi.testclient import TestClient
from api import app, engine
from ranking import demo, evaluate


class RankingTests(unittest.TestCase):
    def test_no_leak(self):
        self.assertNotIn(401, engine.users)
        self.assertEqual(engine.seen(0), {i for d, u, i, w in demo()[1] if d < 20 and u == 0})

    def test_seen(self):
        items = engine.recommend(0, 500)
        self.assertFalse(set(items) & engine.seen(0))
        self.assertEqual(len(set(items)), 240-len(engine.seen(0)))

    def test_api(self):
        client = TestClient(app)
        self.assertEqual(client.get('/recommend/1?k=0').status_code, 422)
        self.assertEqual(client.get('/recommend/401?k=3').json(),
                         {'strategy': 'popular', 'items': engine.recommend(1_000, 3, 'popular')})

    def test_rank(self):
        item = engine.recommend(0, 1)[0]
        out = evaluate(engine, [(20, 0, item, 5)], k=1)
        self.assertEqual(out['models']['hybrid']['warm']['ndcg'], 1)
