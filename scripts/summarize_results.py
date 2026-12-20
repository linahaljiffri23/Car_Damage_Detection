from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
metrics=pd.read_csv(root/'results'/'test_metrics_summary.csv')
eff=pd.read_csv(root/'results'/'corrected_computational_audit.csv')
print('TEST METRICS')
print(metrics.to_string(index=False))
print('\nCOMPUTATIONAL AUDIT')
print(eff.to_string(index=False))
