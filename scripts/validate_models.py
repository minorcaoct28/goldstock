"""Recalculate four-fold VCT validation for the reused, fixed configuration.

The score diagnoses the reduced input schema. It does not choose a new
configuration or epoch and does not examine the final holdout.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from gold_forecasting.data import prepare,chronological_split,write_json
from gold_forecasting.neural import SearchConfig,fold_tensors,model_for,train_epoch,predict
from gold_forecasting.models import seed_everything
from scripts.train_models import ROOT,targets

def validate(asset):
    out=ROOT/asset
    if (out/'vct_revalidation.json').exists():return
    d=prepare('data/raw/stock_prices.xlsx',asset,'2016-06-17','2026-06-17','data/supplemental')
    split,folds=chronological_split(len(d.dates),.75,96,4)
    ch=json.loads((out/'frozen_selection.json').read_text())['neural_and_classical']['VCT']
    cfg=SearchConfig(**ch['config']);epochs=ch['epochs'];hist=[];rows=[];total=0.;count=0
    with np.load(out/'training_labels_and_fold_bases.npz') as z:
        residual=z['residual'];bases=[z[f'fold{k}'] for k in range(1,5)]
    for k,((a,b),base) in enumerate(zip(folds,bases,strict=True),1):
        f=fold_tensors(d,residual,a,b,base);members=[]
        for seed in [42,43,44]:
            seed_everything(seed);m=model_for(d,cfg,'full')
            opt=torch.optim.AdamW(m.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay,foreach=True)
            members.append((seed,m,opt))
        for epoch in range(1,epochs+1):
            forecasts=[]
            for seed,m,opt in members:
                train_epoch(m,opt,f,cfg,seed,epoch);forecasts.append(predict(m,f['validation_x'],f['ym'],f['ys'],cfg.batch)+base)
            p=np.mean(forecasts,axis=0);mse=float(np.mean((p-d.returns[a:b])**2))
            hist.append(dict(fold=k,epoch=epoch,validation_return_mse=mse,validation_n=b-a))
        total+=float(np.sum((p-d.returns[a:b])**2));count+=b-a
        rows.extend(dict(fold=k,date=str(d.dates[i].date()),actual_return=float(d.returns[i]),predicted_return=float(v)) for i,v in zip(range(a,b),p,strict=True))
        print(asset,'VCT forward fold',k,'complete',flush=True)
    pd.DataFrame(hist).to_csv(out/'vct_revalidation_history.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'vct_forward_validation_predictions.csv',index=False)
    write_json(out/'vct_revalidation.json',dict(status='passed',config=ch['config'],epochs=epochs,features=d.features,
              pooled_validation_return_mse=total/count,validation_n=count,folds=4,
              parameter_selection_performed=False,final_holdout_used=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset',choices=targets());a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for t in ([a.asset] if a.asset else targets()):validate(t)
