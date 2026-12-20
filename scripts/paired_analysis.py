"""Compare checkpoints within each seed and audit the selected error cases."""
from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parents[1] / 'results' / 'fair_reruns'
test = root / 'test_evaluation'
metrics = pd.read_csv(test/'test_metrics_all_runs.csv')
timing = pd.read_csv(test/'forward_latency_median_p95.csv')
full = metrics.merge(timing, on=['Model','Seed'], validate='one_to_one')
paired = {}
for metric, factor, unit in [('mAP50',100,'pp'),('Forward_Median_ms',1,'ms')]:
    wide = full.pivot(index='Seed',columns='Model',values=metric)
    for left,right in [('M1','M0'),('M2','M1')]:
        paired[f'{left}_minus_{right}_{unit}'] = factor*(wide[left]-wide[right])
data = pd.DataFrame(paired)
assert list(data.index)==[42,123,2026] and not data.isna().any().any()
data.to_csv(test/'paired_differences.csv')
errors = root/'error_analysis'
cases = pd.read_csv(errors/'error_cases.csv')
counts = pd.crosstab(cases.Class,cases.Error_Type)
assert cases.Image.nunique()==30 and counts.sum().to_dict()=={'False Negative':49,'False Positive':41}
counts.to_csv(errors/'selected_error_counts.csv')
print(data.round(4), counts, sep='\n')
