"""Pooled-panel logistic risk classification with a one-step price-change label."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score,brier_score_loss,confusion_matrix,
                             precision_recall_fscore_support,roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gold_forecasting.data import ASSETS,market_availability,chronological_split,prepare,sha256,write_json


def risk_features(data,lookback):
    rows = []
    for t in range(lookback,len(data.dates)):
        x,own = data.X[t-lookback:t],data.returns[t-lookback:t]
        rows.append(np.concatenate([x[-1],x[-5:].mean(0),x[-20:].mean(0),x[-20:].std(0),
                                    [own[-1],own[-5:].mean(),own[-20:].mean(),own[-20:].std()]]))
    return np.asarray(rows)


def panel_before(records,cutoff):
    x,y = [],[]
    for record in records.values():
        use = record['outcome_available_utc'] <= cutoff
        x.append(record['x'][use])
        y.append(record['y'][use])
    x,y = np.concatenate(x),np.concatenate(y)
    if len(np.unique(y))!=2:
        raise ValueError('Both observed risk-label classes are required in each training fold.')
    return x,y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/raw/stock_prices.xlsx')
    p.add_argument('--supplemental',default='data/supplemental')
    p.add_argument('--target',default='600547.SS')
    p.add_argument('--panel',nargs='+',default=['600547.SS','601899.SS','600489.SS','600988.SS','NEM','02899.HK'])
    p.add_argument('--lookback',type=int,default=96)
    p.add_argument('--train-fraction',type=float,default=.75)
    p.add_argument('--drop-threshold',type=float,default=-.05)
    p.add_argument('--decision-threshold',type=float,default=.5)
    p.add_argument('--start',default='2016-06-17')
    p.add_argument('--end',default='2026-06-17')
    p.add_argument('--max-staleness-days',type=int,default=90,
                   help='Allow known older covariate quotes during cross-market suspensions; targets are never filled.')
    p.add_argument('--outdir',default='outputs/panel_logistic_risk')
    a = p.parse_args()
    if a.train_fraction!=.75 or a.lookback!=96: raise ValueError('Unified paper protocol requires 75:25 and lookback 96.')
    if a.lookback<20 or not -1<a.drop_threshold<0 or not 0<a.decision_threshold<1:
        raise ValueError('Require lookback>=20, -1<drop threshold<0 and 0<probability threshold<1.')
    out = Path(a.outdir)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():
        raise ValueError('Risk output already exists. Choose a new output directory.')
    panels = {name:prepare(a.data,name,a.start,a.end,a.supplemental,a.max_staleness_days)
              for name in dict.fromkeys(a.panel+[a.target])}
    primary = panels[a.target]
    split,folds = chronological_split(len(primary.dates),a.train_fraction,a.lookback,4)
    records = {}
    for name,data in panels.items():
        _,tz,close,_ = ASSETS[name]
        records[name] = dict(x=risk_features(data,a.lookback),
                             y=(np.expm1(data.returns[a.lookback:])<=a.drop_threshold).astype(int),
                             outcome_available_utc=market_availability(data.dates[a.lookback:],name))
    _,tz,close,_ = ASSETS[a.target]
    target = records[a.target]
    scores = []
    for c in [.01,.1,1.]:
        total,count = 0.,0
        for first,stop in folds:
            cutoff = market_availability(primary.dates[first-1:first],a.target)[0]
            x,y = panel_before({name:records[name] for name in a.panel},cutoff)
            model = make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,random_state=42))
            model.fit(x,y)
            pred = model.predict_proba(target['x'][first-a.lookback:stop-a.lookback])[:,1]
            actual = target['y'][first-a.lookback:stop-a.lookback]
            total += float(np.sum((pred-actual)**2))
            count += len(actual)
        scores.append(dict(C=c,pooled_validation_brier=total/count))
    selected = min(scores,key=lambda r:r['pooled_validation_brier'])
    cutoff = market_availability(primary.dates[split-1:split],a.target)[0]
    x,y = panel_before({name:records[name] for name in a.panel},cutoff)
    write_json(out/'frozen_selection.json',dict(config=vars(a),source_sha256=sha256(a.data),candidates=scores,
                                               selected=selected,global_training_cutoff_utc=str(cutoff),
                                               label='next observed-session unadjusted simple price change <= drop_threshold',
                                               feature_definition='preceding-window last, 5/20-observation means and 20-observation std; '
                                                                  'all aligned returns and four target-specific summaries',
                                               panel='pooled training with a shared UTC cutoff; no other-asset test labels'))
    model = make_pipeline(StandardScaler(),LogisticRegression(C=selected['C'],max_iter=2000,random_state=42))
    model.fit(x,y)
    pred = model.predict_proba(target['x'][split-a.lookback:])[:,1]
    actual = target['y'][split-a.lookback:]
    decision = pred>=a.decision_threshold
    precision,recall,f1,_ = precision_recall_fscore_support(actual,decision,average='binary',zero_division=0)
    baseline = np.full(len(actual),float(y.mean()))
    pd.DataFrame(dict(date=primary.dates[split:],origin_date=primary.dates[split-1:-1],
                      observed_simple_price_change=np.expm1(primary.returns[split:]),actual_risk_label=actual,
                      predicted_probability=pred,predicted_risk=decision,
                      training_prevalence_probability=baseline)).to_csv(out/'risk_predictions.csv',index=False)
    joblib.dump(model,out/'panel_logistic.joblib')
    restored=joblib.load(out/'panel_logistic.joblib')
    replay=restored.predict_proba(target['x'][split-a.lookback:])[:,1]
    np.testing.assert_array_equal(pred,replay)
    write_json(out/'checkpoint_verification.json',dict(status='passed',max_absolute_difference=float(np.max(np.abs(replay-pred)))))
    report = dict(status='completed',model='pooled panel logistic risk identification',target=a.target,
                   panel_training_rows=len(y),panel_training_positive_count=int(y.sum()),test_rows=len(actual),
                   test_positive_count=int(actual.sum()),train_end=str(primary.dates[split-1].date()),
                   test_start=str(primary.dates[split].date()),test_end=str(primary.dates[-1].date()),
                   brier=float(brier_score_loss(actual,pred)),
                   training_prevalence_baseline_brier=float(brier_score_loss(actual,baseline)),
                   roc_auc=float(roc_auc_score(actual,pred)) if len(np.unique(actual))==2 else None,
                   average_precision=float(average_precision_score(actual,pred)) if actual.sum()>0 else None,
                   precision=float(precision),recall=float(recall),f1=float(f1),
                   confusion_matrix=confusion_matrix(actual,decision,labels=[0,1]).tolist(),
                   limitations=['New logistic panel experiment; original neural pretraining/fine-tuning not reproduced.',
                                'Unadjusted-price declines can include corporate actions, not solely market crashes.',
                                'One-step identification does not establish multiday or pre-event early warning.',
                                'No post-sample June/July outcomes or recursive covariates fabricated.'])
    write_json(out/'report.json',report)
    print(report)


if __name__ == '__main__':
    main()
