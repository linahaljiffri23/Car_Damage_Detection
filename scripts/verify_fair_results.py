"""Verify supplied result data, not a GPU re-evaluation."""
import json
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'results'/'fair_reruns'
metrics=pd.read_csv(ROOT/'test_evaluation'/'test_metrics_all_runs.csv')
classes=pd.read_csv(ROOT/'test_evaluation'/'classwise_test_metrics_all_runs.csv')
timing=pd.read_csv(ROOT/'test_evaluation'/'forward_latency_median_p95.csv')
summary=pd.read_csv(ROOT/'test_evaluation'/'three_seed_mean_std_summary.csv')
jobs={(m,s) for m in ('M0','M1','M2') for s in (42,123,2026)}|{('ABLATION_DS_ONLY',42)}
expected={'M0':3012018,'M1':3077908,'M2':1740991,'ABLATION_DS_ONLY':1675101}
assert len(metrics)==len(timing)==10 and len(classes)==60
assert set(zip(metrics.Model,metrics.Seed))==jobs==set(zip(timing.Model,timing.Seed))
for m,s in sorted(jobs):
 run=ROOT/'training_runs'/f'{m}_seed{s}'
 df=pd.read_csv(run/'results.csv')
 assert len(df)==100 and df.iloc[:,0].astype(int).tolist()==list(range(1,101)),(m,s,'epoch log')
 args=yaml.safe_load((run/'args.yaml').read_text())
 for k,v in [('epochs',100),('batch',16),('imgsz',640),('optimizer','SGD'),('seed',s),('lr0',.01),('momentum',.937),('weight_decay',.0005)]:
  assert args[k]==v,(m,s,k,args[k])
 init=json.loads((ROOT/'initializations'/f'{m}_seed{s}_metadata.json').read_text())
 assert init['common_start'] and not init['M2_started_from_trained_M1']
 assert len(init['dsconv_modules'])==(27 if m in ('M2','ABLATION_DS_ONLY') else 0)
 r=metrics[(metrics.Model==m)&(metrics.Seed==s)].iloc[0]
 assert r.Parameters==expected[m]
 c=classes[(classes.Model==m)&(classes.Seed==s)]
 assert len(c)==6 and abs(c.AP50.mean()-r.mAP50)<1e-6
 t=timing[(timing.Model==m)&(timing.Seed==s)].iloc[0]
 assert t.Warmup_Runs==20 and t.Timed_Runs==60 and t.GPU=='Tesla T4' and t.Precision_Mode=='FP32'
for m in ('M0','M1','M2'):
 d=metrics[metrics.Model==m];r=summary[summary.Model==m].iloc[0];assert r.Three_Seeds_Complete
 for k in ('Precision','Recall','mAP50','mAP50_95','Parameters','Checkpoint_MiB'):
  assert np.isclose(d[k].mean(),r[k+'_Mean']) and np.isclose(d[k].std(ddof=1),r[k+'_SD'])
print('PASS: 10 complete 100-epoch logs, matched configurations, initialization metadata, 60 class metrics and 10 timing records; mean/SD arithmetic verified.')
print(metrics.groupby('Model')[['mAP50','mAP50_95','Parameters','Checkpoint_MiB']].mean().to_string())
print(timing.groupby('Model')[['Forward_Median_ms','Forward_P95_ms']].mean().to_string())
