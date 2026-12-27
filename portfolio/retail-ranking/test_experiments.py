import unittest
from experiments import demo, train_ranker, Reranked


class RankingExperiment(unittest.TestCase):
    def test_rerank(self):
        catalog, events = demo()
        engine = Reranked(catalog,events)
        engine.ranker = train_ranker(catalog,events)
        self.assertTrue(set(engine.recommend(4,10,'learned')) <= set(engine.recommend(4,50)))
        self.assertEqual(engine.recommend(405,10,'learned'),engine.recommend(405))

    def test_assignment(self):
        from api import experiment
        self.assertEqual(experiment(3,5)['arm'], experiment(3,9)['arm'])

    def test_retail_adapter(self):
        import tempfile
        from pathlib import Path
        import pandas as pd
        from experiments import retailrocket
        with tempfile.TemporaryDirectory() as location:
            path = Path(location)/'events.csv'
            pd.DataFrame([(0,i,i,'view') for i in range(10)] + [(2,0,1,'transaction')],
                         columns=['timestamp','visitorid','itemid','event']).to_csv(path,index=False)
            self.assertEqual(retailrocket(path,1)['models']['popular']['warm']['users'],1)
