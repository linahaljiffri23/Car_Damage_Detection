"""Recreate the validation figure from the ten archived training logs."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parents[1]/'results'/'fair_reruns'
plt.rcParams.update({'pdf.fonttype':42,'font.size':8})
fig,ax=plt.subplots(figsize=(3.5,1.95),layout='constrained')
for name,color,style in zip(['M0','M1','M2','ABLATION_DS_ONLY'],['#294572','#008675','#bf4a16','#52556c'],['-','--','-',':']):
    logs=[pd.read_csv(p,index_col='epoch')['metrics/mAP50(B)'] for p in sorted((base/'training_runs').glob(name+'_seed*/results.csv'))]
    data=pd.concat(logs,axis=1)*100
    assert data.shape==(100,1 if name.startswith('A') else 3) and not data.isna().any().any()
    ax.plot(data.index,data.mean(axis=1),style,color=color,label=name if name.startswith('M') else 'DS-only',lw=1.2)
ax.set(xlabel='Epoch',ylabel='Validation mAP@0.5 (%)',xlim=(1,100),ylim=(0,80),xticks=[1,20,40,60,80,100])
ax.grid(axis='y',alpha=.25)
ax.legend(ncol=2,fontsize=7,loc='lower right',frameon=False)
fig.savefig(base/'figures'/'validation.pdf')
