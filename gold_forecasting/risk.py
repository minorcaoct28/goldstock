"""Architecture/optimizer/pretraining/epoch and threshold search for rare declines.

All tuning uses four target-training forward folds and fold-specific panel UTC cutoffs.
Raw per-epoch validation probabilities are saved for independent score verification.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass,replace
from pathlib import Path
import argparse
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,precision_score,recall_score

from gold_forecasting.data import prepare,market_availability,chronological_split,write_json,sha256
from gold_forecasting.models import seed_everything
from gold_forecasting.neural import SearchConfig,ExpandedEncoder,candidate_configs,local_candidates
from gold_forecasting.neural_panel_risk import eligible_rows,training_scaler,classification_metrics
from gold_forecasting.logistic_panel_risk import risk_features,panel_before


TARGET='600547.SS'
PANEL=['601899.SS','600489.SS','600988.SS','NEM','02899.HK']


@dataclass(frozen=True)
class RiskConfig:
    network:SearchConfig
    pretrain_epochs:int=5
    finetune_lr_ratio:float=1.
    positive_weight:float=1.


def ident(cfg):return hashlib.sha256(json.dumps(asdict(cfg),sort_keys=True).encode()).hexdigest()[:16]


def from_dict(d):return RiskConfig(SearchConfig(**d['network']),d['pretrain_epochs'],d['finetune_lr_ratio'],d['positive_weight'])


class RiskEncoder(ExpandedEncoder):
    def forward(self,x,targets):
        tokens=self.encoder(self.tokens(x));selected=tokens[torch.arange(len(x)),targets]
        return self.head(selected).squeeze(-1)


def tensors(records,rows,mean,scale):
    xs=[];ys=[];ts=[]
    for name in dict.fromkeys(name for name,t in rows):
        indices=np.array([t for n,t in rows if n==name],dtype=int)
        r=records[name];z=torch.tensor((r['data'].X-mean)/scale,dtype=torch.float32)
        windows=z.unfold(0,96,1).permute(0,2,1)
        xs.append(windows[torch.tensor(indices-96)].contiguous())
        ys.append(torch.tensor(r['label'][indices],dtype=torch.float32))
        ts.append(torch.full((len(indices),),r['data'].target_index,dtype=torch.long))
    return dict(x=torch.cat(xs),y=torch.cat(ys),target=torch.cat(ts),mean=mean,scale=scale)


def epoch(model,optimizer,table,network,positive_weight,seed,e,phase=0):
    stream=seed*10000+phase*1000+e;seed_everything(stream)
    order=torch.randperm(len(table['y']),generator=torch.Generator().manual_seed(stream))
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(positive_weight)));model.train();total=0.
    for a in range(0,len(order),network.batch):
        ix=order[a:a+network.batch];optimizer.zero_grad(set_to_none=True)
        value=loss(model(table['x'][ix],table['target'][ix]),table['y'][ix])
        if not torch.isfinite(value):raise FloatingPointError('Nonfinite risk loss.')
        value.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=float(value.detach())*len(ix)
    return total/len(order)


def probabilities(model,table,batch):
    model.eval();parts=[]
    with torch.no_grad():
        for a in range(0,len(table['y']),batch):
            parts.append(torch.sigmoid(model(table['x'][a:a+batch],table['target'][a:a+batch])).numpy().astype(float))
    return np.concatenate(parts)


def prepare_folds(records,folds,transfer):
    primary=records[TARGET]['data'];prepared=[];metadata=[]
    for k,(a,b) in enumerate(folds,1):
        cutoff=market_availability(primary.dates[a-1:a],TARGET)[0]
        target_rows,target_count=eligible_rows(records,[TARGET],cutoff,96)
        panel_rows,panel_count=eligible_rows(records,PANEL,cutoff,96)
        mean,scale=training_scaler(records,panel_rows if transfer else target_rows)
        prepared.append(dict(target=tensors(records,target_rows,mean,scale),
            panel=tensors(records,panel_rows,mean,scale) if transfer else None,
            validation=tensors(records,[(TARGET,t) for t in range(a,b)],mean,scale),a=a,b=b))
        metadata.append(dict(fold=k,cutoff_utc=str(cutoff),panel=panel_count,target=target_count,
            validation_start=str(primary.dates[a].date()),validation_end=str(primary.dates[b-1].date())))
    return prepared,metadata


def trial(records,prepared,cfg,seeds,budget,folder,pretrain_cap=None,patience=16):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);resume=folder/'resume.pt'
    members=[];used_pretrain=min(cfg.pretrain_epochs,pretrain_cap) if pretrain_cap is not None else cfg.pretrain_epochs
    history=[];predictions=[[] for f in prepared];start_epoch=0;best=float('inf');meaningful_best=float('inf');best_epoch=0;bad=0
    saved=torch.load(resume,map_location='cpu',weights_only=False) if resume.exists() else None
    for k,f in enumerate(prepared):
        for seed in seeds:
            seed_everything(seed);model=RiskEncoder(len(records[TARGET]['data'].features),96,0,cfg.network,'standalone')
            if saved is None and f['panel'] is not None:
                optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.network.learning_rate,weight_decay=cfg.network.weight_decay,foreach=True)
                for e in range(1,used_pretrain+1):epoch(model,optimizer,f['panel'],cfg.network,cfg.positive_weight,seed,e,1)
            optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.network.learning_rate*cfg.finetune_lr_ratio,
                                       weight_decay=cfg.network.weight_decay,foreach=True)
            members.append(dict(model=model,optimizer=optimizer,fold=k,seed=seed))
    if saved is not None:
        assert saved['config']==asdict(cfg) and saved['seeds']==seeds and saved['used_pretrain']==used_pretrain
        history=saved['history'];predictions=saved['predictions'];start_epoch=saved['epoch']
        best=saved['best'];meaningful_best=saved.get('meaningful_best',best);best_epoch=saved['best_epoch'];bad=saved['bad']
        for m,s in zip(members,saved['members'],strict=True):m['model'].load_state_dict(s['model']);m['optimizer'].load_state_dict(s['optimizer'])
        if saved['stopped'] or start_epoch>=budget:return json.loads((folder/'summary.json').read_text())
    for e in range(start_epoch+1,budget+1):
        forecasts=[[] for f in prepared];losses=[]
        for m in members:
            f=prepared[m['fold']];losses.append(epoch(m['model'],m['optimizer'],f['target'],cfg.network,cfg.positive_weight,m['seed'],e,2))
            forecasts[m['fold']].append(probabilities(m['model'],f['validation'],cfg.network.batch))
        total=0.;count=0
        for k,(f,ps) in enumerate(zip(prepared,forecasts,strict=True)):
            p=np.mean(ps,axis=0);predictions[k].append(p);actual=f['validation']['y'].numpy()
            total+=float(np.sum((p-actual)**2));count+=len(actual)
        score=total/count;meaningful=score<meaningful_best*(1.-1e-5)
        if meaningful:meaningful_best=score
        if score<best:best=score;best_epoch=e
        bad=0 if meaningful else bad+1;stopped=e>=24 and bad>=patience
        history.append(dict(epoch=e,pooled_validation_brier=score,training_binary_cross_entropy=float(np.mean(losses))))
        result=dict(config=asdict(cfg),config_id=ident(cfg),epochs=best_epoch,epochs_completed=e,
            pooled_validation_brier=best,seeds=seeds,used_pretrain_epochs=used_pretrain,
            stopped_by_patience=stopped,unresolved_epoch_boundary=not stopped,
            requested_budget=budget,validation_n=count)
        if stopped or e==budget or e%4==0:
            checkpoint=dict(config=asdict(cfg),seeds=seeds,used_pretrain=used_pretrain,epoch=e,
                best=best,meaningful_best=meaningful_best,best_epoch=best_epoch,bad=bad,stopped=stopped,history=history,predictions=predictions,
                members=[dict(model=m['model'].state_dict(),optimizer=m['optimizer'].state_dict()) for m in members])
            temporary=folder/'resume.tmp.pt';torch.save(checkpoint,temporary);temporary.replace(resume)
            write_json(folder/'summary.json',result);write_json(folder/'history.json',history)
        if stopped:break
    for k,f in enumerate(prepared,1):
        np.savez_compressed(folder/f'fold{k}_probabilities.npz',target_indices=np.arange(f['a'],f['b']),
            actual_label=f['validation']['y'].numpy(),probability_by_epoch=np.asarray(predictions[k-1]))
    return result


def risk_candidates(transfer,count=24):
    rng=np.random.default_rng(7525);out=[]
    for index,n in enumerate(candidate_configs('standalone',count,7525)):
        n=replace(n,loss='bce')
        out.append(RiskConfig(n,5 if index==0 and transfer else int(rng.choice([1,3,5,10,20])) if transfer else 0,
            float(rng.choice([.1,.5,1.,3.])) if transfer and index>0 else 1.,
            float(rng.choice([1.,2.,5.,10.])) if index>0 else 1.))
    return out


def threshold(actual,prob):
    candidates=np.unique(np.concatenate([[.5,np.nextafter(np.max(prob),np.inf)],prob]))
    scored=[]
    for value in candidates:
        prediction=prob>=value
        scored.append(dict(threshold=float(value),f1=float(f1_score(actual,prediction,zero_division=0)),
            precision=float(precision_score(actual,prediction,zero_division=0)),recall=float(recall_score(actual,prediction,zero_division=0))))
    selected=max(scored,key=lambda r:(r['f1'],r['precision'],r['threshold']))
    return selected,scored


def search_risk(records,prepared,transfer,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'selected.json').exists():return json.loads((folder/'selected.json').read_text())
    configs=risk_candidates(transfer);mapping={ident(c):c for c in configs};records_search=[]
    def run(c,seeds,budget,stage,cap=None):
        used=min(c.pretrain_epochs,cap) if cap is not None else c.pretrain_epochs
        name=ident(c)+f'_p{used}_seeds'+'-'.join(map(str,seeds));trial_folder=folder/'trials'/name
        result=trial(records,prepared,c,seeds,budget,trial_folder,cap)
        row=dict(stage=stage,trial_folder=str(trial_folder),**result);records_search.append(row)
        write_json(folder/'search_records.json',records_search)
        print('Risk',transfer,stage,len(records_search),'pretrain',used,'epoch',result['epochs'],'Brier',result['pooled_validation_brier'],flush=True)
        return row
    first=[run(c,[42],4,'screen',3) for c in configs]
    promoted=sorted(first,key=lambda r:r['pooled_validation_brier'])[:6]
    if ident(configs[0]) not in {r['config_id'] for r in promoted}:promoted.append(first[0])
    middle=[run(mapping[r['config_id']],[42],32,'promoted') for r in promoted]
    survivors=sorted(middle,key=lambda r:r['pooled_validation_brier'])[:3]
    if ident(configs[0]) not in {r['config_id'] for r in survivors}:survivors.append(next(r for r in middle if r['config_id']==ident(configs[0])))
    final=[]
    def confirm(c,stage):
        r=run(c,[42,43,44],128,stage);budget=128
        while r['unresolved_epoch_boundary'] and not r['stopped_by_patience'] and budget<512:
            budget*=2;r=run(c,[42,43,44],budget,stage+'_epoch_extension')
        return r
    for r in survivors:final.append(confirm(mapping[r['config_id']],'ensemble'))
    best=min(final,key=lambda r:r['pooled_validation_brier']);bad=0
    for round_index in range(4):
        cfg=from_dict(best['config'])
        near=[replace(cfg,network=replace(n,loss='bce')) for n in local_candidates(cfg.network,'standalone',3,8000+round_index)]
        if transfer:near.append(replace(cfg,pretrain_epochs=max(1,cfg.pretrain_epochs*2)))
        fresh=[]
        for c in near:
            mapping[ident(c)]=c;fresh.append(run(c,[42],32,f'local_{round_index+1}'))
        for r in sorted(fresh,key=lambda r:r['pooled_validation_brier'])[:2]:final.append(confirm(mapping[r['config_id']],f'local_ensemble_{round_index+1}'))
        new=min(final,key=lambda r:r['pooled_validation_brier'])
        change=(best['pooled_validation_brier']-new['pooled_validation_brier'])/best['pooled_validation_brier']
        best=new;bad=bad+1 if change<=1e-4 else 0
        if bad>=2:break
    pretrain_status='not_applicable' if not transfer else 'interior'
    if transfer and from_dict(best['config']).pretrain_epochs>=20:
        previous=best;insignificant=0
        for _ in range(3):
            c=replace(from_dict(previous['config']),pretrain_epochs=min(160,from_dict(previous['config']).pretrain_epochs*2))
            r=confirm(c,'pretrain_boundary');final.append(r)
            change=(previous['pooled_validation_brier']-r['pooled_validation_brier'])/previous['pooled_validation_brier']
            if r['pooled_validation_brier']<best['pooled_validation_brier']:best=r
            insignificant=insignificant+1 if change<=1e-4 else 0
            if change<=0 or insignificant>=2:pretrain_status='plateau_or_validation_deterioration';break
            previous=r
        else:pretrain_status='pretraining_budget_limit'
    actual=[];prob=[]
    for k in range(1,5):
        with np.load(Path(best['trial_folder'])/f'fold{k}_probabilities.npz') as z:
            actual.extend(z['actual_label']);prob.extend(z['probability_by_epoch'][best['epochs']-1])
    alarm,alarm_scores=threshold(np.array(actual),np.array(prob))
    pd.DataFrame(alarm_scores).to_csv(folder/'training_validation_threshold_scores.csv',index=False)
    result=dict(**best,selected_threshold=alarm['threshold'],threshold_objective='maximum training-validation F1, then precision, then threshold',
        distinct_configurations=len({r['config_id'] for r in records_search}),independently_tuned=True,
        local_convergence=bad>=2,pretrain_boundary_status=pretrain_status,global_optimality_proved=False,
        fully_evaluated_finalists=[dict(config=r['config'],epochs=r['epochs'],pooled_validation_brier=r['pooled_validation_brier']) for r in final])
    write_json(folder/'selected.json',result);return result


def fit_final(records,selected,transfer,split,root):
    cfg=from_dict(selected['config']);primary=records[TARGET]['data']
    cutoff=market_availability(primary.dates[split-1:split],TARGET)[0]
    target_rows,target_count=eligible_rows(records,[TARGET],cutoff,96);panel_rows,panel_count=eligible_rows(records,PANEL,cutoff,96)
    mean,scale=training_scaler(records,panel_rows if transfer else target_rows)
    target=tensors(records,target_rows,mean,scale);panel=tensors(records,panel_rows,mean,scale) if transfer else None
    test=tensors(records,[(TARGET,t) for t in range(split,len(primary.dates))],mean,scale);all_prob=[]
    name='transfer' if transfer else 'scratch'
    for seed in [42,43,44]:
        path=root/f'{name}_seed{seed}.pt';seed_everything(seed)
        model=RiskEncoder(len(primary.features),96,0,cfg.network,'standalone');prehistory=[];history=[]
        if path.exists():model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['state_dict'])
        else:
            if transfer:
                opt=torch.optim.AdamW(model.parameters(),lr=cfg.network.learning_rate,weight_decay=cfg.network.weight_decay,foreach=True)
                for e in range(1,cfg.pretrain_epochs+1):prehistory.append(epoch(model,opt,panel,cfg.network,cfg.positive_weight,seed,e,1))
            opt=torch.optim.AdamW(model.parameters(),lr=cfg.network.learning_rate*cfg.finetune_lr_ratio,weight_decay=cfg.network.weight_decay,foreach=True)
            for e in range(1,selected['epochs']+1):history.append(epoch(model,opt,target,cfg.network,cfg.positive_weight,seed,e,2))
            torch.save(dict(state_dict=model.state_dict(),config=asdict(cfg),selection=selected,seed=seed,
                mean=mean,scale=scale,lookback=96,features=primary.features,training_cutoff_utc=str(cutoff),
                pretraining_history=prehistory,training_history=history),path)
        all_prob.append(probabilities(model,test,cfg.network.batch))
    return np.mean(all_prob,axis=0),test['y'].numpy().astype(int),panel_count,target_count


def logistic_search(records,folds,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    primary=records[TARGET]['data'];log_records={}
    for name,r in records.items():
        d=r['data'];log_records[name]=dict(x=risk_features(d,96),y=r['label'][96:],
            outcome_available_utc=market_availability(d.dates[96:],name))
    target=log_records[TARGET];scores=[]
    def model(c,penalty,weight):
        return make_pipeline(StandardScaler(),LogisticRegression(C=c,penalty=penalty,
            solver='lbfgs' if penalty=='l2' else 'liblinear',class_weight=weight,max_iter=10000,random_state=42))
    def evaluate(c,penalty,weight):
        config=dict(C=float(c),penalty=penalty,class_weight=weight);folder=root/'cv'/hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
        folder.mkdir(parents=True,exist_ok=True);cached=folder/'score.json'
        if cached.exists():return json.loads(cached.read_text())
        total=0.;n=0;actuals=[];probs=[]
        for k,(a,b) in enumerate(folds,1):
            cutoff=market_availability(primary.dates[a-1:a],TARGET)[0];x,y=panel_before(log_records,cutoff)
            m=model(c,penalty,weight);m.fit(x,y);p=m.predict_proba(target['x'][a-96:b-96])[:,1];actual=target['y'][a-96:b-96]
            total+=float(np.sum((p-actual)**2));n+=len(actual);actuals.extend(actual);probs.extend(p)
            np.savez_compressed(folder/f'fold{k}.npz',actual_label=actual,predicted_probability=p,target_indices=np.arange(a,b))
        row=dict(config=config,pooled_validation_brier=total/n,folder=str(folder));write_json(cached,row);return row
    selected_file=root/'selected.json'
    if selected_file.exists():selected=json.loads(selected_file.read_text())
    else:
        for penalty in ['l2','l1']:
            for weight in [None,'balanced']:
                for c in np.logspace(-8,4,13):
                    r=evaluate(c,penalty,weight);scores.append(r);write_json(root/'search_results.json',scores)
        best=min(scores,key=lambda r:r['pooled_validation_brier']);bad=0
        for _ in range(6):
            old=best['pooled_validation_brier'];cfg=best['config']
            for factor in [.1,np.sqrt(.1),np.sqrt(10.),10.]:
                c=float(np.clip(cfg['C']*factor,1e-14,1e8));scores.append(evaluate(c,cfg['penalty'],cfg['class_weight']))
            best=min(scores,key=lambda r:r['pooled_validation_brier']);change=(old-best['pooled_validation_brier'])/old
            bad=bad+1 if change<=1e-5 else 0
            if bad>=2:break
        actual=[];prob=[]
        for k in range(1,5):
            with np.load(Path(best['folder'])/f'fold{k}.npz') as z:actual.extend(z['actual_label']);prob.extend(z['predicted_probability'])
        alarm,alarm_scores=threshold(np.array(actual),np.array(prob))
        selected=dict(**best,selected_threshold=alarm['threshold'],local_convergence=bad>=2,
            distinct_configs=len({json.dumps(r['config'],sort_keys=True) for r in scores}),global_optimality_proved=False)
        write_json(root/'selected.json',selected);write_json(root/'search_results.json',scores)
        pd.DataFrame(alarm_scores).to_csv(root/'training_validation_threshold_scores.csv',index=False)
    split=int(.75*len(primary.dates));cutoff=market_availability(primary.dates[split-1:split],TARGET)[0]
    x,y=panel_before(log_records,cutoff);cfg=selected['config'];m=model(cfg['C'],cfg['penalty'],cfg['class_weight'])
    write_json(root/'frozen_selection.json',dict(selected=selected,global_training_cutoff_utc=str(cutoff),
        source_sha256=sha256('data/raw/stock_prices.xlsx'),config=cfg));m.fit(x,y);joblib.dump(m,root/'panel_logistic.joblib')
    prob=m.predict_proba(target['x'][split-96:])[:,1];actual=target['y'][split-96:]
    metrics=classification_metrics(actual,prob,selected['selected_threshold'])
    pd.DataFrame(dict(date=primary.dates[split:],actual_risk_label=actual,predicted_probability=prob,
        predicted_risk=prob>=selected['selected_threshold'],training_prevalence_probability=float(y.mean()))).to_csv(root/'risk_predictions.csv',index=False)
    write_json(root/'report.json',dict(status='completed',model='expanded pooled panel logistic',target=TARGET,
        panel_training_rows=len(y),panel_training_positive_count=int(y.sum()),test_rows=len(actual),test_positive_count=int(actual.sum()),
        test_start=str(primary.dates[split].date()),test_end=str(primary.dates[-1].date()),
        selected_threshold=selected['selected_threshold'],selection=selected,**metrics))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='outputs/risk')
    p.add_argument('--logistic-root',default='outputs/logistic_risk');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();sources=['gold_forecasting/risk.py','gold_forecasting/neural.py','gold_forecasting/models.py','gold_forecasting/data.py',
                                       'gold_forecasting/neural_panel_risk.py','gold_forecasting/logistic_panel_risk.py']
    manifest=dict(configuration=vars(a),source_sha256=sha256('data/raw/stock_prices.xlsx'),code_sha256={s:sha256(s) for s in sources},
        supplemental_sha256=sha256('data/supplemental/manifest.json'),calendar_sha256=sha256('data/calendars/manifest.json'),
        target=TARGET,panel=PANEL,label='next observed unadjusted close decline <= -5%',
        split=.75,lookback=96,initial_candidates=24,initial_pretrain_epochs=[1,3,5,10,20],
        initial_finetune_budget=128,epoch_hard_limit=512,pretrain_hard_limit=160,
        threshold_selection='training-only pooled forward-validation F1',global_optimality_proved=False)
    path=root/'run_manifest.json'
    if path.exists():
        if json.loads(path.read_text())!=manifest:raise ValueError('Risk code/config changed; use a fresh directory.')
    else:write_json(path,manifest)
    records={}
    for name in [TARGET]+PANEL:
        data=prepare('data/raw/stock_prices.xlsx',name,'2016-06-17','2026-06-17','data/supplemental')
        records[name]=dict(data=data,label=(np.expm1(data.returns)<=-.05).astype(int),available=market_availability(data.dates,name))
    primary=records[TARGET]['data'];split,folds=chronological_split(len(primary.dates),.75,96,4)
    selections={};probabilities_final={};validation_meta=[]
    for transfer,name in [(True,'Panel pretrained + target finetuned'),(False,'Target-only CNN-iTransformer')]:
        prepared,meta=prepare_folds(records,folds,transfer);validation_meta=meta
        selected=search_risk(records,prepared,transfer,root/('transfer_search' if transfer else 'scratch_search'))
        selections[name]=selected;write_json(root/'selections_in_progress.json',selections)
        prob,actual,panel_counts,target_counts=fit_final(records,selected,transfer,split,root)
        probabilities_final[name]=prob
    cutoff=market_availability(primary.dates[split-1:split],TARGET)[0]
    selected=dict(selected_epochs={name:r['epochs'] for name,r in selections.items()},models=selections,
        training_cutoff_utc=str(cutoff),panel=panel_counts,target=target_counts,validation=validation_meta,
        test_start=str(primary.dates[split].date()),test_end=str(primary.dates[-1].date()),
        train_windows=split-96,test_windows=len(primary.dates)-split,
        decision_threshold={name:r['selected_threshold'] for name,r in selections.items()})
    write_json(root/'frozen_selection.json',selected)
    metrics=[];frame=pd.DataFrame(dict(date=primary.dates[split:],actual_risk_label=actual,
        observed_simple_price_change=np.expm1(primary.returns[split:])))
    for name,prob in probabilities_final.items():
        threshold_value=selections[name]['selected_threshold']
        metrics.append(dict(model=name,decision_threshold=threshold_value,**classification_metrics(actual,prob,threshold_value)))
        metrics.append(dict(model=name+' (fixed threshold 0.5)',decision_threshold=.5,**classification_metrics(actual,prob,.5)))
        frame[f'probability::{name}']=prob;frame[f'predicted::{name}']=prob>=threshold_value
    prevalence=float(records[TARGET]['label'][96:split].mean());constant=np.full(len(actual),prevalence)
    metrics.append(dict(model='Target training prevalence',decision_threshold=.5,**classification_metrics(actual,constant,.5)))
    frame['training_prevalence_probability']=prevalence;frame.to_csv(root/'risk_predictions.csv',index=False)
    pd.DataFrame(metrics).to_csv(root/'risk_metrics.csv',index=False)
    write_json(root/'report.json',dict(status='completed',target=TARGET,selection=selected,metrics=metrics,
        runtime_seconds=time.perf_counter()-started,limitations=['Finite, budgeted multi-fidelity empirical search, not a global optimum proof.',
        'Thresholds were chosen on training-validation labels; test metrics do not choose thresholds.',
        'Unadjusted declines may include corporate actions; this is not a verified crash taxonomy.']))
    logistic_search(records,folds,a.logistic_root)


if __name__=='__main__':main()
