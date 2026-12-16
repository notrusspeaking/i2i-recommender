import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from main import DAY, FEATURES, candidate_sql, metrics, prepare, rank_lists, predict


class PipelineTest(unittest.TestCase):
    def test_ties_and_top_k_are_deterministic(self):
        d=pd.DataFrame({'qid':[0,0,0,1,1], 'item_id':[5,3,8,2,-1], 'score':[1,1,2,0,0]})
        self.assertEqual(rank_lists(d,'score',limit=2),{0:[8,3],1:[-1,2]})

    def test_metrics_and_empty_queries(self):
        pred={0:[5,9,7],1:[2]}
        result=metrics(pred,{0:{5,7}},[0,1])
        expected=(1+1/math.log2(4))/(1+1/math.log2(3))
        self.assertAlmostEqual(result['ndcg10_positive'],expected)
        self.assertAlmostEqual(result['ndcg10_all'],expected/2)
        self.assertEqual(result['recall100_positive'],1)

    def test_filters_cold_fallback_and_future_invariance(self):
        c=duckdb.connect()
        c.execute('''CREATE TABLE catalog(item_id INTEGER,microcat_id INTEGER,region_id INTEGER,location_id INTEGER);
            INSERT INTO catalog VALUES (1,10,20,30),(2,10,20,30),(3,10,20,31),
            (4,10,99,30),(5,99,20,30),(6,10,20,30),(8,11,21,30),(9,11,21,30),(10,12,22,30);
            CREATE TABLE history(user_id INTEGER,item_id INTEGER,event_type VARCHAR,
                event_time_offset_us BIGINT,microcat_id INTEGER,region_id INTEGER,location_id INTEGER);
            INSERT INTO history VALUES (100,1,'view',-5000,10,20,30),
                (100,2,'first_text_message',-4000,10,20,30),
                (100,3,'view',-3000,10,20,31),
                (101,1,'view',-5000,10,20,30),(101,3,'favorite',-2000,10,20,31),
                (102,7,'view',-4000,10,20,30),(100,4,'favorite',-5000,10,99,30),
                (100,5,'favorite',-5000,99,20,30);
            CREATE TABLE q(qid INTEGER,request_id VARCHAR,user_id INTEGER,anchor_item_id INTEGER,
                anchor_view_offset_us BIGINT,microcat_id INTEGER,region_id INTEGER,anchor_location INTEGER);
            INSERT INTO q VALUES (0,'q0',100,1,-5000,10,20,30),(1,'q1',200,8,-5000,11,21,30),
                (2,'q2',300,10,-5000,12,22,30);
            CREATE TABLE requests_extra AS SELECT request_id,qid AS file_row_number FROM q;
            CREATE TABLE requests AS SELECT * FROM requests_extra WHERE request_id='q2' ''')
        prepare(c,0)
        before=c.execute(candidate_sql(0,3,0)).fetchdf()
        items=before[before.qid==0].item_id.tolist()
        self.assertIn(3,items) # previously viewed and not contacted is allowed
        self.assertIn(6,items) # unobserved, active fallback
        for invalid in [1,2,4,5,7]:
            self.assertNotIn(invalid,items)
        self.assertEqual(before[before.qid==1].item_id.tolist(),[9])
        self.assertNotIn(2,before.qid.tolist()) # no eligible item besides the anchor
        self.assertFalse(before[FEATURES].isna().any().any())
        # A future contact must change neither candidates nor any feature.
        c.execute("INSERT INTO history VALUES (100,3,'first_text_message',1000,10,20,31)")
        prepare(c,0)
        after=c.execute(candidate_sql(0,3,0)).fetchdf()
        pd.testing.assert_frame_equal(before,after)

        class DummyModel:
            def predict(self,frame,**kwargs):
                assert len(frame)>0
                return [0.0]*len(frame)

        with TemporaryDirectory() as directory:
            predict(c,DummyModel(),Path(directory),batch_size=1)
            submitted=pd.read_csv(Path(directory)/'answer.csv',keep_default_na=False)
            self.assertEqual(submitted.to_dict('records'),[{'request_id':'q2','item_ids':''}])
        c.execute(f'UPDATE history SET event_time_offset_us=event_time_offset_us-{DAY}')
        c.execute(f'UPDATE q SET anchor_view_offset_us=anchor_view_offset_us-{DAY}')
        prepare(c,-DAY)
        shifted=c.execute(candidate_sql(0,3,-DAY)).fetchdf()
        pd.testing.assert_frame_equal(before,shifted)
        c.close()


if __name__=='__main__':
    unittest.main()
