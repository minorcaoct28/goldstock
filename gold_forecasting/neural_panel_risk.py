"""Explicit CNN-iTransformer panel pretraining and target-only fine-tuning.

Labels describe next observed-session unadjusted price declines,
not corporate-action-adjusted crashes.
All panel outcomes must be available by the SAME UTC training cutoff.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from sklearn.metrics import (average_precision_score,brier_score_loss,confusion_matrix,
                             precision_recall_fscore_support,roc_auc_score,log_loss)

from gold_forecasting.data import prepare,market_availability,chronological_split,sha256,write_json,CALENDAR_DIR
from gold_forecasting.models import NeuralConfig,VariableEncoder,seed_everything


class RiskEncoder(VariableEncoder):
    def forward(self,x,target_indices):
        tokens=self.encoder(self.tokens(x))
        selected=tokens[torch.arange(len(x)),target_indices]
        return self.head(selected).squeeze(-1)


class RiskWindows(Dataset):
    def __init__(self,records,rows,mean,scale,lookback):
        self.rows,self.lookback=rows,lookback
        self.x={name:torch.tensor((r['data'].X-mean)/scale,dtype=torch.float32) for name,r in records.items()}
        self.records=records

    def __len__(self): return len(self.rows)

    def __getitem__(self,index):
        name,t=self.rows[index]
        record=self.records[name]
        return (self.x[name][t-self.lookback:t],record['data'].target_index,
                np.float32(record['label'][t]))


def eligible_rows(records,names,cutoff,lookback):
    rows=[]
    counts=[]
    for name in names:
        r=records[name]
        indices=np.flatnonzero((r['available']<=cutoff)&(np.arange(len(r['label']))>=lookback))
        rows.extend((name,int(i)) for i in indices)
        counts.append(dict(asset=name,training_windows=len(indices),positive_count=int(r['label'][indices].sum()),
                           last_outcome_utc=str(r['available'][indices[-1]]) if len(indices) else None))
    if not rows: raise ValueError('No panel rows available at common cutoff.')
    return rows,counts


def training_scaler(records,rows):
    # Unique preceding feature rows per asset; no validation/test features.
    last={}
    for name,t in rows: last[name]=max(t,last.get(name,0))
    x=np.concatenate([records[name]['data'].X[:stop] for name,stop in last.items()])
    return x.mean(0),np.maximum(x.std(0),1e-6)


def train(model,records,rows,mean,scale,lookback,cfg,seed,epochs,validation_rows=None):
    loader=DataLoader(RiskWindows(records,rows,mean,scale,lookback),batch_size=cfg.batch,shuffle=True,
                      generator=torch.Generator().manual_seed(seed))
    # A fresh optimizer is deliberately created at the fine-tuning stage.
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    criterion=nn.BCEWithLogitsLoss()
    history=[]
    for epoch in range(1,epochs+1):
        model.train();total=0.
        for x,target,y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(x,target),y)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();total+=loss.item()*len(y)
        row=dict(epoch=epoch,training_binary_cross_entropy=total/len(rows))
        if validation_rows is not None:
            prob=predict(model,records,validation_rows,mean,scale,lookback,cfg.batch)
            actual=np.array([records[name]['label'][t] for name,t in validation_rows])
            row['validation_squared_error_sum']=float(np.sum((prob-actual)**2))
            row['validation_n']=len(actual)
            row['validation_brier']=row['validation_squared_error_sum']/len(actual)
        history.append(row)
    return history


def predict(model,records,rows,mean,scale,lookback,batch=128):
    model.eval();predictions=[]
    loader=DataLoader(RiskWindows(records,rows,mean,scale,lookback),batch_size=batch,shuffle=False)
    with torch.no_grad():
        for x,target,y in loader: predictions.append(torch.sigmoid(model(x,target)).numpy().astype(float))
    return np.concatenate(predictions)


def new_model(records,target,lookback,cfg,seed):
    seed_everything(seed)
    return RiskEncoder(len(records[target]['data'].features),lookback,0,cfg)


def classification_metrics(actual,prob,threshold):
    decision=prob>=threshold
    p,r,f,_=precision_recall_fscore_support(actual,decision,average='binary',zero_division=0)
    return dict(n=len(actual),positive_count=int(actual.sum()),brier=float(brier_score_loss(actual,prob)),
                log_loss=float(log_loss(actual,np.clip(prob,1e-9,1-1e-9),labels=[0,1])),
                roc_auc=float(roc_auc_score(actual,prob)) if len(np.unique(actual))==2 else None,
                average_precision=float(average_precision_score(actual,prob)) if actual.sum() else None,
                precision=float(p),recall=float(r),f1=float(f),
                predicted_positive_count=int(decision.sum()),
                confusion_matrix=confusion_matrix(actual,decision,labels=[0,1]).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/raw/stock_prices.xlsx');p.add_argument('--supplemental',default='data/supplemental')
    p.add_argument('--target',default='600547.SS')
    p.add_argument('--panel',nargs='+',default=['601899.SS','600489.SS','600988.SS','NEM','02899.HK'])
    p.add_argument('--lookback',type=int,default=96);p.add_argument('--train-fraction',type=float,default=.75)
    p.add_argument('--pretrain-epochs',type=int,default=5);p.add_argument('--finetune-epochs',type=int,default=10)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--drop-threshold',type=float,default=-.05);p.add_argument('--decision-threshold',type=float,default=.5)
    p.add_argument('--outdir',default='outputs/panel_neural_risk')
    a=p.parse_args();out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    if a.train_fraction!=.75 or a.lookback!=96: raise ValueError('Unified paper protocol requires 75:25 and lookback 96.')
    if (out/'run_manifest.json').exists(): raise ValueError('Use a fresh risk output directory.')
    if a.target in a.panel or len(set(a.panel))!=len(a.panel): raise ValueError('Pretraining panel must be unique and exclude the target.')
    if a.pretrain_epochs<1 or a.finetune_epochs<1 or not a.seeds or len(set(a.seeds))!=len(a.seeds): raise ValueError('Positive epochs and distinct seeds required.')
    if not -1<a.drop_threshold<0 or not 0<a.decision_threshold<1: raise ValueError('Invalid fixed label/decision threshold.')
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    started=time.perf_counter();cfg=NeuralConfig()
    records={}
    for name in [a.target]+a.panel:
        data=prepare(a.data,name,'2016-06-17','2026-06-17',a.supplemental)
        records[name]=dict(data=data,label=(np.expm1(data.returns)<=a.drop_threshold).astype(int),
                           available=market_availability(data.dates,name))
    primary=records[a.target]['data']
    if any(r['data'].features!=primary.features for r in records.values()): raise ValueError('Panel feature order mismatch.')
    split,folds=chronological_split(len(primary.dates),a.train_fraction,a.lookback,4)
    manifest=dict(configuration=vars(a),neural_configuration=asdict(cfg),source_sha256=sha256(a.data),
                  code_sha256={f:sha256(Path(__file__).resolve().parents[1]/f) for f in ['gold_forecasting/neural_panel_risk.py','gold_forecasting/data.py','gold_forecasting/models.py']},
                  supplemental_sha256=sha256(Path(a.supplemental)/'manifest.json'),
                  calendar_sha256=sha256(CALENDAR_DIR/'manifest.json'),
                  label='next observed-session unadjusted simple close change <= -5%; no label normalization',
                  horizon='one observed target session; no recursive probability/price extrapolation',
                  tuning='fixed d32/CNN4/layers2/heads4 capacity and 5 panel-pretrain epochs; target fine-tune and scratch epochs 1..10 selected independently by pooled Brier over four expanding folds; seed42 only',
                  fine_tuning='all model layers updated on target-only windows; panel scaler retained; AdamW state reset; unweighted binary cross entropy; no oversampling or post-test threshold tuning',
                  historical_holdout_previously_viewed=True,
                  split_basis='floor(0.75 * aligned usable log-return rows); first 96 training rows are window context',
                  test_policy='weights frozen after training; each next-session window uses only already-observed history; seed-mean probabilities')
    write_json(out/'run_manifest.json',manifest)
    search=[];fold_counts=[]
    for fold,(first,stop) in enumerate(folds,1):
        cutoff=market_availability(primary.dates[first-1:first],a.target)[0]
        panel_rows,counts=eligible_rows(records,a.panel,cutoff,a.lookback)
        target_rows,target_counts=eligible_rows(records,[a.target],cutoff,a.lookback)
        val=[(a.target,t) for t in range(first,stop)]
        fold_counts.append(dict(fold=fold,cutoff_utc=str(cutoff),panel=counts,target=target_counts,
                                validation_start=str(primary.dates[first].date()),validation_end=str(primary.dates[stop-1].date())))
        mean,scale=training_scaler(records,panel_rows)
        model=new_model(records,a.target,a.lookback,cfg,a.seeds[0])
        prehistory=train(model,records,panel_rows,mean,scale,a.lookback,cfg,a.seeds[0],a.pretrain_epochs)
        history=train(model,records,target_rows,mean,scale,a.lookback,cfg,a.seeds[0],a.finetune_epochs,val)
        search.extend(dict(model='Panel pretrained + target finetuned',fold=fold,**row) for row in history)
        mean,scale=training_scaler(records,target_rows)
        model=new_model(records,a.target,a.lookback,cfg,a.seeds[0])
        history=train(model,records,target_rows,mean,scale,a.lookback,cfg,a.seeds[0],a.finetune_epochs,val)
        search.extend(dict(model='Target-only CNN-iTransformer',fold=fold,**row) for row in history)
        print(f'Risk validation fold {fold}/4 completed',flush=True)
    frame=pd.DataFrame(search);frame.to_csv(out/'validation_search.csv',index=False)
    scores=frame.groupby(['model','epoch'],sort=True)[['validation_squared_error_sum','validation_n']].sum().reset_index()
    scores['pooled_validation_brier']=scores.validation_squared_error_sum/scores.validation_n
    scores.to_csv(out/'validation_epoch_scores.csv',index=False)
    selected={name:int(group.sort_values(['pooled_validation_brier','epoch']).iloc[0].epoch) for name,group in scores.groupby('model')}
    cutoff=market_availability(primary.dates[split-1:split],a.target)[0]
    panel_rows,counts=eligible_rows(records,a.panel,cutoff,a.lookback)
    target_rows,target_counts=eligible_rows(records,[a.target],cutoff,a.lookback)
    test=[(a.target,t) for t in range(split,len(primary.dates))]
    selection=dict(selected_epochs=selected,training_cutoff_utc=str(cutoff),panel=counts,target=target_counts,
                   validation=fold_counts,test_start=str(primary.dates[split].date()),test_end=str(primary.dates[-1].date()),
                   train_windows=len(target_rows),test_windows=len(test),decision_threshold=a.decision_threshold,
                   note='This selection is written before fitting final seeds and evaluating holdout labels.')
    write_json(out/'frozen_selection.json',selection)
    predictions={};checks=[];seed_metrics=[]
    for name in selected:
        mean,scale=training_scaler(records,panel_rows if name.startswith('Panel') else target_rows)
        per_seed=[]
        for seed in a.seeds:
            model=new_model(records,a.target,a.lookback,cfg,seed)
            prehistory=[]
            if name.startswith('Panel'):
                prehistory=train(model,records,panel_rows,mean,scale,a.lookback,cfg,seed,a.pretrain_epochs)
                torch.save(dict(state_dict=model.state_dict(),mean=mean,scale=scale,config=asdict(cfg),
                                features=primary.features,lookback=a.lookback,seed=seed,training_cutoff_utc=str(cutoff)),out/f'panel_pretrained_seed{seed}.pt')
            history=train(model,records,target_rows,mean,scale,a.lookback,cfg,seed,selected[name])
            prob=predict(model,records,test,mean,scale,a.lookback,cfg.batch)
            checkpoint=out/f'{"transfer" if name.startswith("Panel") else "scratch"}_seed{seed}.pt'
            torch.save(dict(state_dict=model.state_dict(),mean=mean,scale=scale,config=asdict(cfg),
                            features=primary.features,lookback=a.lookback,seed=seed,model=name,selected_epochs=selected[name],
                            training_cutoff_utc=str(cutoff),pretraining_history=prehistory,training_history=history),checkpoint)
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
            restored=new_model(records,a.target,a.lookback,NeuralConfig(**saved['config']),seed)
            restored.load_state_dict(saved['state_dict'])
            check=predict(restored,records,test,saved['mean'],saved['scale'],a.lookback,cfg.batch)
            np.testing.assert_array_equal(check,prob)
            checks.append(dict(file=checkpoint.name,max_absolute_difference=float(np.max(np.abs(check-prob)))))
            predictions[f'{name}::seed{seed}']=prob;per_seed.append(prob)
            seed_metrics.append(dict(model=name,seed=seed,**classification_metrics(records[a.target]['label'][split:],prob,a.decision_threshold)))
            print(f'Risk final {name}, seed {seed} completed and reloaded',flush=True)
        predictions[name]=np.mean(per_seed,axis=0)
    prevalence=float(np.mean([records[n]['label'][t] for n,t in target_rows]))
    predictions['Target training prevalence']=np.full(len(test),prevalence)
    actual=records[a.target]['label'][split:]
    result=pd.DataFrame(dict(date=primary.dates[split:],origin_date=primary.dates[split-1:-1],
                             origin_utc=market_availability(primary.dates[split-1:-1],a.target),
                             actual_risk_label=actual,observed_simple_change=np.expm1(primary.returns[split:]),**predictions))
    result.to_csv(out/'risk_predictions.csv',index=False)
    metrics=[dict(model=name,**classification_metrics(actual,predictions[name],a.decision_threshold)) for name in selected]
    metrics.append(dict(model='Target training prevalence',**classification_metrics(actual,predictions['Target training prevalence'],a.decision_threshold)))
    pd.DataFrame(metrics).to_csv(out/'risk_metrics.csv',index=False)
    pd.DataFrame(seed_metrics).to_csv(out/'risk_metrics_by_seed.csv',index=False)
    write_json(out/'checkpoint_verification.json',dict(status='passed',checks=checks,pretrained_checkpoints=3,
                                                      note='All six final classifier checkpoints reloaded; each reproduces its probabilities exactly.'))
    write_json(out/'report.json',dict(status='completed',target=a.target,selection=selection,metrics=metrics,
                runtime_seconds=time.perf_counter()-started,
                limitations=['New fully specified classifier; original undocumented weights/probabilities are not reproduced.',
                             'Labels are unadjusted-price declines and can include corporate actions.',
                             f'{int(actual.sum())} positive holdout observations out of {len(actual)}; no claim of reliable early warning or risk-control profitability.',
                             'Test period ends 2026-06-17; June/July event source verification is separate, not a recursive forecast.']))
    print(pd.DataFrame(metrics)[['model','brier','roc_auc','recall','predicted_positive_count']].to_string(index=False))


if __name__=='__main__': main()
