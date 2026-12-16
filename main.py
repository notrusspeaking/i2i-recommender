"""Reproducible, time-aware item-to-item recommendation pipeline.

All times are integer microseconds relative to the dataset's common cutoff.
Run python main.py --help for the complete local workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

DAY = 86_400_000_000
SEED = 42


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def literal(path):
    return "'" + str(path).replace("'", "''") + "'"


def connect(data: Path, cache: Path, name: str):
    cache.mkdir(parents=True, exist_ok=True)
    c = duckdb.connect(str(cache / f'{name}.duckdb'))
    c.execute("SET threads=4; SET memory_limit='1800MB'; SET preserve_insertion_order=false")
    c.execute(f"SET temp_directory={literal(cache / (name + '_tmp'))}")
    for table in ['catalog', 'history', 'requests', 'requests_extra']:
        options=', file_row_number=true' if table.startswith('requests') else ''
        c.execute(f'CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet({literal(data / (table + ".parquet"))}{options})')
    return c


def execute(c, name, sql):
    start = time.monotonic()
    c.execute(f'CREATE OR REPLACE TABLE {name} AS {sql}')
    log(f'{name}: {c.execute(f"SELECT count(*) FROM {name}").fetchone()[0]:,} rows, {time.monotonic()-start:.1f}s')


def make_queries(c, cutoff, limit=30_000, positive_only=False):
    """Mimic anchors from the 6h before a common cutoff; no future features.

    Future labels may select training groups, as in standard learning-to-rank.
    Evaluation queries are sampled independently of their future outcomes.
    """
    if cutoff == 0:
        execute(c, 'q', '''SELECT row_number() OVER (ORDER BY request_id)-1 AS qid,
            r.*, c.microcat_id, c.region_id, c.location_id AS anchor_location
            FROM requests_extra r JOIN catalog c ON r.anchor_item_id=c.item_id''')
        return
    execute(c, 'q_all', f'''SELECT user_id, item_id AS anchor_item_id,
        max(event_time_offset_us) AS anchor_view_offset_us,
        c.microcat_id, c.region_id, c.location_id AS anchor_location
        FROM history h JOIN catalog c USING(item_id)
        WHERE event_type='view' AND event_time_offset_us >= {cutoff-DAY//4}
          AND event_time_offset_us < {cutoff}
        GROUP BY user_id,item_id,c.microcat_id,c.region_id,c.location_id''')
    execute(c, 'prior_messages', f'''SELECT DISTINCT user_id,item_id FROM history
        WHERE event_type='first_text_message' AND event_time_offset_us < {cutoff}''')
    execute(c, 'future_messages', f'''SELECT DISTINCT h.user_id,h.item_id,c.microcat_id,c.region_id
        FROM history h JOIN catalog c USING(item_id)
        ANTI JOIN prior_messages p USING(user_id,item_id)
        WHERE event_type='first_text_message' AND event_time_offset_us >= {cutoff}
          AND event_time_offset_us < {cutoff+DAY}''')
    condition = '''WHERE EXISTS (SELECT 1 FROM future_messages f WHERE
        f.user_id=a.user_id AND f.microcat_id=a.microcat_id AND f.region_id=a.region_id
        AND f.item_id<>a.anchor_item_id)''' if positive_only else ''
    execute(c, 'q', f'''WITH selected AS (SELECT * FROM q_all a {condition}
        ORDER BY hash(user_id,anchor_item_id,{SEED}),user_id,anchor_item_id LIMIT {limit})
        SELECT row_number() OVER (ORDER BY user_id,anchor_item_id)-1 AS qid,
        'v_' || user_id || '_' || anchor_item_id AS request_id,* FROM selected''')
    execute(c, 'labels', '''SELECT q.qid,f.item_id FROM q JOIN future_messages f
        USING(user_id,microcat_id,region_id) WHERE f.item_id<>q.anchor_item_id''')
    c.execute('DROP TABLE q_all; DROP TABLE future_messages; DROP TABLE prior_messages')


def prepare(c, cutoff):
    """Materialize bounded retrieval indexes using only events strictly < cutoff."""
    # Decimal sums make decayed weights independent of parallel aggregation order.
    execute(c, 'item_stats', f'''SELECT item_id,
        count(*) FILTER(WHERE event_type='view') AS views28,
        count(*) FILTER(WHERE event_type='view' AND event_time_offset_us >= {cutoff-7*DAY}) AS views7,
        count(*) FILTER(WHERE event_type='view' AND event_time_offset_us >= {cutoff-DAY}) AS views1,
        count(*) FILTER(WHERE event_type='favorite') AS favorites,
        count(*) FILTER(WHERE event_type='first_text_message') AS messages,
        ({cutoff}-max(event_time_offset_us))/{DAY}.0 AS item_age,
        sum(cast(CASE event_type WHEN 'first_text_message' THEN 8 WHEN 'favorite' THEN 3 ELSE 1 END
            * exp((event_time_offset_us-({cutoff}))/{3*DAY}.0) AS DECIMAL(18,6)))::FLOAT AS pop_score
        FROM history WHERE event_time_offset_us < {cutoff} GROUP BY item_id''')
    execute(c, 'popular', '''SELECT c.*,s.pop_score,
        row_number() OVER (PARTITION BY microcat_id,region_id ORDER BY pop_score DESC,c.item_id) AS pop_rank
        FROM item_stats s JOIN catalog c USING(item_id)
        QUALIFY pop_rank<=100''')
    execute(c, 'local_popular', '''SELECT c.item_id,c.microcat_id,c.region_id,c.location_id,
        row_number() OVER (PARTITION BY microcat_id,region_id,location_id ORDER BY pop_score DESC,c.item_id) AS local_rank
        FROM item_stats s JOIN catalog c USING(item_id) QUALIFY local_rank<=40''')
    # Full-catalog fallback is necessary for groups with no past interactions.
    execute(c, 'fallback', '''SELECT *,row_number() OVER
        (PARTITION BY microcat_id,region_id ORDER BY item_id) AS fallback_rank
        FROM catalog QUALIFY fallback_rank<=100''')
    execute(c, 'user_items', f'''SELECT h.user_id,h.item_id,
        count(*) FILTER(WHERE event_type='view') AS user_views,
        count(*) FILTER(WHERE event_type='favorite') AS user_favorites,
        count(*) FILTER(WHERE event_type='first_text_message') AS user_messages,
        max(event_time_offset_us) AS user_last_time,
        ({cutoff}-max(event_time_offset_us))/{DAY}.0 AS user_age
        FROM history h SEMI JOIN (SELECT DISTINCT user_id FROM q) u USING(user_id)
        WHERE event_time_offset_us < {cutoff} GROUP BY h.user_id,h.item_id''')
    execute(c, 'personal', '''SELECT u.*,c.microcat_id,c.region_id,
        row_number() OVER (PARTITION BY user_id,microcat_id,region_id
        ORDER BY (2*ln(1+user_views)+4*ln(1+user_favorites)+3*exp(-user_age/3)) DESC,u.item_id) AS personal_rank
        FROM user_items u JOIN catalog c USING(item_id)
        WHERE user_messages=0 QUALIFY personal_rank<=60''')
    execute(c, 'co_ui', f'''WITH a AS (
        SELECT user_id,item_id,microcat_id,region_id,max(event_time_offset_us) AS t,
        max(CASE event_type WHEN 'first_text_message' THEN 3 WHEN 'favorite' THEN 1.5 ELSE 1 END)::FLOAT AS action
        FROM history WHERE event_time_offset_us >= {cutoff-7*DAY} AND event_time_offset_us < {cutoff}
        GROUP BY user_id,item_id,microcat_id,region_id)
        SELECT *,count(*) OVER(PARTITION BY user_id,microcat_id,region_id) AS n
        FROM a QUALIFY row_number() OVER(PARTITION BY user_id,microcat_id,region_id ORDER BY t DESC,item_id)<=20''')
    execute(c, 'co_degree', 'SELECT item_id,count(*) AS degree FROM co_ui GROUP BY item_id')
    execute(c, 'co_pairs', f'''SELECT a.item_id AS anchor_item_id,b.item_id,
        count(*)::INTEGER AS co_support,
        sum(cast(b.action*exp((greatest(a.t,b.t)-({cutoff}))/{3*DAY}.0)/sqrt(a.n) AS DECIMAL(18,8)))::FLOAT AS co_weight
        FROM (SELECT * FROM co_ui SEMI JOIN (SELECT DISTINCT anchor_item_id FROM q) q
              ON co_ui.item_id=q.anchor_item_id) a
        JOIN co_ui b ON a.user_id=b.user_id AND a.microcat_id=b.microcat_id AND a.region_id=b.region_id
            AND a.item_id<>b.item_id AND abs(a.t-b.t)<={DAY}
        GROUP BY a.item_id,b.item_id''')
    c.execute('DROP TABLE co_ui')
    execute(c, 'neighbors', '''WITH scored AS (
        SELECT p.anchor_item_id,p.item_id,co_support,
        (co_weight/pow(a.degree*b.degree,0.35)*co_support/(co_support+2.0))::FLOAT AS co_score
        FROM co_pairs p JOIN co_degree a ON p.anchor_item_id=a.item_id
        JOIN co_degree b ON p.item_id=b.item_id)
        SELECT *,row_number() OVER(PARTITION BY anchor_item_id ORDER BY co_score DESC,item_id) AS co_rank
        FROM scored QUALIFY co_rank<=100''')
    c.execute('DROP TABLE co_pairs; DROP TABLE co_degree; CHECKPOINT')


FEATURES = ['log_views28','log_views7','log_views1','log_favorites','log_messages',
    'item_age','log_pop','contact_rate','favorite_rate','trend',
    'log_user_views','log_user_favorites','user_age','time_from_anchor',
    'same_location','from_personal','from_co','from_popular','from_local',
    'personal_rr','co_rr','pop_rr','local_rr','log_co_support','co_score','retrieval_score']


def candidate_sql(lo, hi, cutoff):
    """Return the actual top-100 pool, with hard filters before ranking.

    Restrict feature tables to this batch before joining: otherwise each batch
    builds hash tables over tens of millions of irrelevant user/item rows.
    """
    return f'''WITH bq AS (SELECT * FROM q WHERE qid>={lo} AND qid<{hi}),
    raw AS (
      SELECT q.qid,p.item_id,1 AS src,p.personal_rank AS r,0::FLOAT AS cs,0 AS support
      FROM bq q JOIN personal p USING(user_id,microcat_id,region_id)
      UNION ALL SELECT q.qid,n.item_id,2,n.co_rank,n.co_score,n.co_support
      FROM bq q JOIN neighbors n USING(anchor_item_id)
      UNION ALL SELECT q.qid,p.item_id,3,p.pop_rank,0,0 FROM bq q JOIN popular p USING(microcat_id,region_id)
      UNION ALL SELECT q.qid,p.item_id,4,p.local_rank,0,0 FROM bq q JOIN local_popular p
        ON q.microcat_id=p.microcat_id AND q.region_id=p.region_id AND q.anchor_location=p.location_id
      UNION ALL SELECT q.qid,p.item_id,5,p.fallback_rank,0,0 FROM bq q JOIN fallback p USING(microcat_id,region_id)),
    merged AS (SELECT qid,item_id,
      max((src=1)::INT) AS from_personal,max((src=2)::INT) AS from_co,
      max((src=3)::INT) AS from_popular,max((src=4)::INT) AS from_local,
      max(CASE WHEN src=1 THEN 1.0/r ELSE 0 END) AS personal_rr,
      max(CASE WHEN src=2 THEN 1.0/r ELSE 0 END) AS co_rr,
      max(CASE WHEN src=3 THEN 1.0/r ELSE 0 END) AS pop_rr,
      max(CASE WHEN src=4 THEN 1.0/r ELSE 0 END) AS local_rr,
      max(CASE WHEN src=5 THEN 1.0/r ELSE 0 END) AS fallback_rr,
      max(cs) AS co_score,max(support) AS co_support
      FROM raw GROUP BY qid,item_id),
    batch_ui AS MATERIALIZED (SELECT u.* FROM user_items u SEMI JOIN bq USING(user_id)),
    batch_stats AS MATERIALIZED (SELECT s.* FROM item_stats s SEMI JOIN merged USING(item_id)),
    batch_catalog AS MATERIALIZED (SELECT c.* FROM catalog c SEMI JOIN merged USING(item_id)),
    enriched AS (SELECT m.*,
      ln(1+coalesce(s.views28,0))::FLOAT AS log_views28,
      ln(1+coalesce(s.views7,0))::FLOAT AS log_views7,
      ln(1+coalesce(s.views1,0))::FLOAT AS log_views1,
      ln(1+coalesce(s.favorites,0))::FLOAT AS log_favorites,
      ln(1+coalesce(s.messages,0))::FLOAT AS log_messages,
      coalesce(s.item_age,29)::FLOAT AS item_age,
      ln(1+coalesce(s.pop_score,0))::FLOAT AS log_pop,
      ((coalesce(s.messages,0)+1.0)/(coalesce(s.views28,0)+30))::FLOAT AS contact_rate,
      ((coalesce(s.favorites,0)+1.0)/(coalesce(s.views28,0)+30))::FLOAT AS favorite_rate,
      ((coalesce(s.views1,0)+1.0)/(coalesce(s.views7,0)+7))::FLOAT AS trend,
      ln(1+coalesce(u.user_views,0))::FLOAT AS log_user_views,
      ln(1+coalesce(u.user_favorites,0))::FLOAT AS log_user_favorites,
      coalesce(u.user_age,29)::FLOAT AS user_age,
      coalesce((u.user_last_time-q.anchor_view_offset_us)/{DAY}.0,-29)::FLOAT AS time_from_anchor,
      (c.location_id=q.anchor_location)::FLOAT AS same_location,
      ln(1+co_support)::FLOAT AS log_co_support,
      (CASE WHEN from_personal=1 THEN 2*ln(1+u.user_views)+4*ln(1+u.user_favorites)+3*exp(-u.user_age/3) ELSE 0 END
        + 4*co_rr + 0.6*pop_rr + 0.4*local_rr + 0.00001*fallback_rr)::FLOAT AS retrieval_score
      FROM merged m JOIN bq q USING(qid) JOIN batch_catalog c ON m.item_id=c.item_id
      LEFT JOIN batch_stats s ON m.item_id=s.item_id
      LEFT JOIN batch_ui u ON q.user_id=u.user_id AND m.item_id=u.item_id
      WHERE m.item_id<>q.anchor_item_id AND c.microcat_id=q.microcat_id AND c.region_id=q.region_id
        AND coalesce(u.user_messages,0)=0),
    short AS (SELECT * FROM enriched QUALIFY row_number() OVER(PARTITION BY qid ORDER BY retrieval_score DESC,item_id)<=100)
    SELECT * FROM short ORDER BY qid,item_id'''


def metrics(predictions, labels, query_ids, k=10):
    """Binary gain DCG from the task (not 2**relevance-1 for graded labels)."""
    ndcg = recall = 0.0
    positive = 0
    for qid in query_ids:
        relevant = labels.get(int(qid), set())
        if not relevant:
            continue
        positive += 1
        result = predictions.get(int(qid), [])
        dcg = sum(1/math.log2(i+2) for i,x in enumerate(result[:k]) if int(x) in relevant)
        ideal = sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
        ndcg += dcg / ideal
        recall += len(set(map(int,result[:100])) & relevant)/len(relevant)
    n = len(query_ids)
    return {'queries':n, 'positive_queries':positive,
        'ndcg10_all':ndcg/max(n,1),'ndcg10_positive':ndcg/max(positive,1),
        'recall100_all':recall/max(n,1),'recall100_positive':recall/max(positive,1)}


def get_model():
    return CatBoostRanker(iterations=300, depth=6, learning_rate=0.07,
        loss_function='YetiRank', random_seed=SEED, thread_count=4,
        l2_leaf_reg=5, verbose=50, allow_writing_files=False)


def training_examples(c, cutoff, destination, batch_size):
    n = c.execute('SELECT count(*) FROM q').fetchone()[0]
    labels = c.execute('SELECT qid,item_id,1::FLOAT AS target FROM labels').fetchdf()
    chunks = []
    for lo in range(0,n,batch_size):
        d = c.execute(candidate_sql(lo,lo+batch_size,cutoff)).fetchdf()
        d = d.merge(labels,on=['qid','item_id'],how='left')
        d['target'] = d.target.fillna(0).astype(np.float32)
        # Never inject a missed target into the retrieval pool.
        d = d[d.groupby('qid').target.transform('max')>0]
        chunks.append(d[['qid','item_id',*FEATURES,'target']])
        log(f'train candidates {min(lo+batch_size,n):,}/{n:,}, retained {len(d):,}')
    result = pd.concat(chunks,ignore_index=True).sort_values(['qid','item_id'])
    for f in FEATURES:
        result[f] = result[f].astype(np.float32)
    result.to_parquet(destination,index=False)
    return result


def fit_model(frame, path):
    model = get_model()
    log(f'fit: {len(frame):,} candidates, {frame.qid.nunique():,} queries')
    model.fit(Pool(frame[FEATURES],frame.target,group_id=frame.qid.to_numpy()))
    model.save_model(str(path))
    return model


def rank_lists(d, score, limit=None):
    ranked=d.sort_values(['qid',score,'item_id'],ascending=[True,False,True])
    if limit is not None:
        ranked=ranked.groupby('qid',sort=False).head(limit)
    return ranked.groupby('qid',sort=False).item_id.agg(list).to_dict()


def evaluate(c, cutoff, model, batch_size):
    qids = c.execute('SELECT qid FROM q ORDER BY qid').fetchnumpy()['qid']
    rows = c.execute('SELECT qid,item_id FROM labels').fetchall()
    labels = {}
    for qid,item in rows:
        labels.setdefault(qid,set()).add(item)
    predictions = {x:{} for x in ['hybrid','catboost']}
    timing=[]
    for lo in range(0,len(qids),batch_size):
        start=time.monotonic()
        d=c.execute(candidate_sql(lo,lo+batch_size,cutoff)).fetchdf()
        if not d.empty:
            d['model_score']=model.predict(d[FEATURES],thread_count=4)
            predictions['hybrid'].update(rank_lists(d,'retrieval_score'))
            predictions['catboost'].update(rank_lists(d,'model_score'))
        timing.append(time.monotonic()-start)
        log(f'validation {min(lo+batch_size,len(qids)):,}/{len(qids):,}')
    # A true popularity-only baseline has its own retrieval pool, not hybrid's pool.
    baseline = c.execute('''SELECT q.qid,p.item_id,p.pop_score FROM q JOIN popular p USING(microcat_id,region_id)
        LEFT JOIN user_items u ON q.user_id=u.user_id AND p.item_id=u.item_id
        WHERE p.item_id<>q.anchor_item_id AND coalesce(u.user_messages,0)=0''').fetchdf()
    predictions['popularity']=rank_lists(baseline,'pop_score')
    result={name:metrics(pred,labels,qids) for name,pred in predictions.items()}
    result['batch_seconds']={'median':float(np.median(timing)),'max':max(timing),'batch_size':batch_size}
    return result


def predict(c, model, output, batch_size):
    q=c.execute('SELECT qid,request_id FROM q ORDER BY qid').fetchdf()
    answers=[]
    for lo in range(0,len(q),batch_size):
        d=c.execute(candidate_sql(lo,lo+batch_size,0)).fetchdf()
        ranked={}
        if not d.empty:
            d['model_score']=model.predict(d[FEATURES],thread_count=4)
            ranked=rank_lists(d,'model_score',limit=10)
        for row in q.iloc[lo:lo+batch_size].itertuples(index=False):
            answers.append((row.request_id,' '.join(map(str,ranked.get(row.qid,[])[:10]))))
        log(f'predict {min(lo+batch_size,len(q)):,}/{len(q):,}')
    extra=pd.DataFrame(answers,columns=['request_id','item_ids'])
    # Restore the exact input ordering for both requested files.
    source=c.execute('SELECT request_id FROM requests_extra ORDER BY file_row_number').fetchdf()
    source.merge(extra,on='request_id',validate='one_to_one').to_csv(output/'answer_extra.csv',index=False,lineterminator='\n')
    source=c.execute('SELECT request_id FROM requests ORDER BY file_row_number').fetchdf()
    source.merge(extra,on='request_id',validate='one_to_one').to_csv(output/'answer.csv',index=False,lineterminator='\n')


def validate_submission(data, output, cache):
    c=connect(data,cache,'checks')
    results={}
    for name in ['answer','answer_extra']:
        path=output/(name+'.csv')
        source='requests' if name=='answer' else 'requests_extra'
        c.execute(f"CREATE OR REPLACE VIEW submitted AS SELECT * FROM read_csv({literal(path)},header=true,all_varchar=true,nullstr='')")
        c.execute('''CREATE OR REPLACE TABLE exploded AS SELECT request_id,
            try_cast(unnest(string_split(item_ids,' ')) AS INTEGER) AS item_id FROM submitted WHERE item_ids IS NOT NULL''')
        checks={
          'missing_requests':f'SELECT count(*) FROM {source} ANTI JOIN submitted USING(request_id)',
          'unknown_requests':f'SELECT count(*) FROM submitted ANTI JOIN {source} USING(request_id)',
          'duplicate_requests':'SELECT count(*) FROM (SELECT request_id FROM submitted GROUP BY 1 HAVING count(*)>1)',
          'duplicate_items':'SELECT count(*) FROM (SELECT request_id,item_id FROM exploded GROUP BY 1,2 HAVING count(*)>1)',
          'too_many_items':'SELECT count(*) FROM (SELECT request_id FROM exploded GROUP BY 1 HAVING count(*)>10)',
          'invalid_items':'''SELECT count(*) FROM exploded e LEFT JOIN catalog c USING(item_id) WHERE c.item_id IS NULL''',
          'wrong_group_or_anchor':f'''SELECT count(*) FROM exploded e JOIN {source} r USING(request_id)
            JOIN catalog a ON r.anchor_item_id=a.item_id JOIN catalog b ON e.item_id=b.item_id
            WHERE a.microcat_id<>b.microcat_id OR a.region_id<>b.region_id OR e.item_id=r.anchor_item_id''',
          'previously_contacted':f'''SELECT count(*) FROM exploded e JOIN {source} r USING(request_id)
            JOIN (SELECT DISTINCT user_id,item_id FROM history WHERE event_type='first_text_message' AND event_time_offset_us<0) h
            ON r.user_id=h.user_id AND e.item_id=h.item_id'''}
        result={key:c.execute(sql).fetchone()[0] for key,sql in checks.items()}
        assert all(v==0 for v in result.values()),result
        result['rows']=c.execute('SELECT count(*) FROM submitted').fetchone()[0]
        result['fewer_than_10']=c.execute('''SELECT count(*) FROM submitted s LEFT JOIN
            (SELECT request_id,count(*) n FROM exploded GROUP BY 1) e USING(request_id) WHERE coalesce(n,0)<10''').fetchone()[0]
        result['bytes']=path.stat().st_size
        result['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        if name=='answer':
            assert result['bytes']<=5_000_000
        results[name]=result
    c.close()
    return results


def remove_database(cache, name):
    for path in [cache/(name+'.duckdb'),cache/(name+'.duckdb.wal')]:
        path.unlink(missing_ok=True)
    shutil.rmtree(cache/(name+'_tmp'),ignore_errors=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--cache',type=Path,default=Path('cache'))
    parser.add_argument('--output',type=Path,default=Path('.'))
    parser.add_argument('--stage',choices=['all','train','validate','predict','infer','check'],default='all')
    parser.add_argument('--batch-size',type=int,default=3000)
    parser.add_argument('--train-queries',type=int,default=12000)
    parser.add_argument('--validation-queries',type=int,default=30000)
    parser.add_argument('--keep-databases',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'reports').mkdir(exist_ok=True)
    args.cache.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    if args.stage in ['all','train']:
        c=connect(args.data,args.cache,'train')
        make_queries(c,-2*DAY,args.train_queries,True)
        prepare(c,-2*DAY)
        frame=training_examples(c,-2*DAY,args.cache/'train.parquet',args.batch_size)
        fit_model(frame,args.output/'validation_model.cbm')
        del frame
        c.close()
        if not args.keep_databases: remove_database(args.cache,'train')
    if args.stage in ['all','validate']:
        model=CatBoostRanker();model.load_model(str(args.output/'validation_model.cbm'))
        c=connect(args.data,args.cache,'validation')
        make_queries(c,-DAY,args.validation_queries,False)
        prepare(c,-DAY)
        result=evaluate(c,-DAY,model,args.batch_size)
        result['protocol']={'train_cutoff_days':-2,'validation_cutoff_days':-1,
            'target_hours':24,'anchor_lookback_hours':6,'seed':SEED,'candidate_limit':100}
        (args.output/'reports'/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
        log(json.dumps(result,indent=2))
        # This data is added to final fitting only AFTER the holdout is scored.
        training_examples(c,-DAY,args.cache/'validation.parquet',args.batch_size)
        c.close()
        if not args.keep_databases: remove_database(args.cache,'validation')
    if args.stage in ['all','predict']:
        a=pd.read_parquet(args.cache/'train.parquet')
        b=pd.read_parquet(args.cache/'validation.parquet')
        b.qid+=int(a.qid.max())+1
        frame=pd.concat([a,b],ignore_index=True).sort_values(['qid','item_id'])
        del a,b
        model=fit_model(frame,args.output/'model.cbm')
        importance=pd.DataFrame({'feature':FEATURES,'importance':model.get_feature_importance(type='PredictionValuesChange')})
        importance.sort_values('importance',ascending=False).to_csv(args.output/'reports'/'feature_importance.csv',index=False)
        del frame
    if args.stage in ['all','predict','infer']:
        if args.stage=='infer':
            model=CatBoostRanker();model.load_model(str(args.output/'model.cbm'))
        c=connect(args.data,args.cache,'final')
        make_queries(c,0)
        prepare(c,0)
        predict(c,model,args.output,args.batch_size)
        c.close()
        if not args.keep_databases: remove_database(args.cache,'final')
    if args.stage in ['all','predict','infer','check']:
        result=validate_submission(args.data,args.output,args.cache)
        (args.output/'reports'/'submission_checks.json').write_text(json.dumps(result,indent=2)+'\n')
        log(json.dumps(result,indent=2))
        remove_database(args.cache,'checks')
    log(f'completed in {(time.monotonic()-start)/60:.1f} minutes')


if __name__=='__main__':
    main()
