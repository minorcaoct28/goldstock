"""Resumable multi-fidelity forward-CV neural search; test labels never enter search.

All promoted finalists are compared using the same three-seed ensemble objective.
Epoch budgets extend automatically if validation is still improving at the boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from pathlib import Path
import copy
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gold_forecasting.models import VariableEncoder, LSTMModel, seed_everything
from gold_forecasting.data import write_json


@dataclass(frozen=True)
class SearchConfig:
    d_model:int=32
    cnn_channels:int=4
    heads:int=4
    layers:int=2
    ff:int=64
    dropout:float=.1
    learning_rate:float=1e-4
    weight_decay:float=1e-4
    batch:int=64
    kernel:int=3
    loss:str='huber'


class DenseConv1d(nn.Conv1d):
    """Equivalent stride-one convolution evaluated by one batched GEMM.

    A large batch of very small per-variable Conv1d calls is slow on macOS ARM.
    This keeps the same weights, padding, architecture and trainable parameters.
    """
    def forward(self,x):
        if self.groups!=1 or self.stride!=(1,) or self.dilation!=(1,):
            return super().forward(x)
        n,c,_=x.shape;k=self.kernel_size[0];p=self.padding[0]
        windows=F.pad(x,(p,p)).unfold(-1,k,1).permute(0,2,1,3)
        value=F.linear(windows.reshape(-1,c*k),self.weight.reshape(self.out_channels,-1),self.bias)
        return value.reshape(n,windows.shape[1],self.out_channels).permute(0,2,1)


class ExpandedEncoder(VariableEncoder):
    def __init__(self,n_features,lookback,target_index,cfg,kind):
        super().__init__(n_features,lookback,target_index,cfg,
                         use_cnn=kind!='without_cnn',use_transformer=kind!='without_itransformer')
        if kind!='without_cnn':
            self.temporal=nn.Sequential(DenseConv1d(1,cfg.cnn_channels,cfg.kernel,padding=cfg.kernel//2),nn.GELU(),
                DenseConv1d(cfg.cnn_channels,cfg.cnn_channels,cfg.kernel,padding=cfg.kernel//2),nn.GELU())


def model_for(data,cfg,kind):
    return LSTMModel(len(data.features),cfg) if kind=='lstm' else ExpandedEncoder(
        len(data.features),96,data.target_index,cfg,kind)


def config_id(cfg):
    return hashlib.sha256(json.dumps(asdict(cfg),sort_keys=True).encode()).hexdigest()[:16]


def normalize_config(cfg,kind):
    # Inactive parameters do not consume fictitious independent trials.
    if kind=='lstm':
        cfg=replace(cfg,cnn_channels=1,heads=1,ff=cfg.d_model,kernel=1,
                    dropout=0. if cfg.layers==1 else cfg.dropout)
    elif kind=='without_cnn':cfg=replace(cfg,cnn_channels=1,kernel=1)
    elif kind=='without_itransformer':cfg=replace(cfg,heads=1,layers=1,ff=cfg.d_model)
    return cfg


def candidate_configs(kind,count=24,seed=7525,legacy=None,fixed_capacity=False):
    rng=np.random.default_rng(seed);configs=[];seen=set()
    def add(cfg):
        if fixed_capacity:cfg=replace(cfg,d_model=32,cnn_channels=4,heads=4,layers=2,ff=64)
        cfg=normalize_config(cfg,kind)
        if config_id(cfg) not in seen:configs.append(cfg);seen.add(config_id(cfg))
    if legacy:
        add(SearchConfig(**legacy))
    add(SearchConfig());add(SearchConfig(d_model=64,cnn_channels=8,ff=128,learning_rate=3e-4))
    while len(configs)<count:
        d=int(rng.choice([16,32,64,96,128]));heads=int(rng.choice([2,4,8]))
        cfg=SearchConfig(d_model=d,cnn_channels=int(rng.choice([2,4,8,16])),heads=heads,
            layers=int(rng.choice([1,2,3])),ff=int(d*rng.choice([1,2,4])),
            dropout=float(rng.choice([0.,.1,.2,.3,.5])),
            learning_rate=float(10.**rng.uniform(-5,-2.5)),
            weight_decay=float(10.**rng.uniform(-7,-2)),batch=int(rng.choice([32,64,128])),
            kernel=int(rng.choice([3,5,7])),loss=str(rng.choice(['huber','mse'])))
        add(cfg)
    return configs


def local_candidates(cfg,kind,count,seed,fixed_capacity=False):
    rng=np.random.default_rng(seed);out=[];seen={config_id(cfg)}
    fields=['learning_rate','weight_decay','dropout','batch','loss']
    if not fixed_capacity:fields+=['d_model','layers']
    if kind not in ['lstm','without_cnn']:fields+=['cnn_channels','kernel']
    for _ in range(1000):
        field=str(rng.choice(fields));values=asdict(cfg)
        if field in ['learning_rate','weight_decay']:
            values[field]=float(np.clip(values[field]*rng.choice([.2,.5,2.,5.]),
                1e-7 if field=='learning_rate' else 1e-10,.03 if field=='learning_rate' else .1))
        elif field=='dropout':values[field]=float(np.clip(values[field]+rng.choice([-.1,.1]),0.,.6))
        elif field=='batch':values[field]=int(rng.choice([32,64,128,256]))
        elif field=='loss':values[field]='mse' if cfg.loss=='huber' else 'huber'
        elif field=='d_model':
            values[field]=int(np.clip(cfg.d_model*rng.choice([.5,2.]),8,256))
            values['ff']=values[field]*2
        elif field=='layers':values[field]=int(np.clip(cfg.layers+rng.choice([-1,1]),1,4))
        elif field=='cnn_channels':values[field]=int(np.clip(cfg.cnn_channels*rng.choice([.5,2.]),1,32))
        elif field=='kernel':values[field]=int(rng.choice([1,3,5,7,9]))
        new=normalize_config(SearchConfig(**values),kind)
        if config_id(new) not in seen:
            out.append(new);seen.add(config_id(new))
        if len(out)>=count:break
    return out


def fold_tensors(data,labels,a,b,base=None):
    mean=data.X[:a].mean(0);scale=np.maximum(data.X[:a].std(0),1e-6)
    z=torch.tensor((data.X[:b]-mean)/scale,dtype=torch.float32)
    windows=z.unfold(0,96,1).permute(0,2,1)[:b-96].contiguous()
    y=labels[96:a];ym=float(y.mean());ys=max(float(y.std()),1e-8)
    if not np.isfinite(y).all():raise ValueError('Unknown training labels cannot be filled.')
    return dict(x=windows[:a-96],y=torch.tensor((y-ym)/ys,dtype=torch.float32),
        validation_x=windows[a-96:b-96],actual=data.returns[a:b],
        base=np.zeros(b-a) if base is None else base,ym=ym,ys=ys,a=a,b=b,
        parameters=dict(x_mean=mean,x_std=scale,target_mean=ym,target_std=ys))


def train_epoch(model,optimizer,fold,cfg,seed,epoch):
    # The epoch-specific streams allow exact continuation across halving stages.
    seed_everything(seed*10000+epoch)
    order=torch.randperm(len(fold['y']),generator=torch.Generator().manual_seed(seed*10000+epoch))
    criterion=nn.MSELoss() if cfg.loss=='mse' else nn.HuberLoss(delta=1.)
    model.train();total=0.
    for start in range(0,len(order),cfg.batch):
        indices=order[start:start+cfg.batch]
        optimizer.zero_grad(set_to_none=True)
        value=criterion(model(fold['x'][indices]),fold['y'][indices])
        if not torch.isfinite(value):raise FloatingPointError('Nonfinite neural training loss.')
        value.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        total+=float(value.detach())*len(indices)
    return total/len(order)


def predict(model,x,mean,scale,batch):
    model.eval();parts=[]
    with torch.no_grad():
        for a in range(0,len(x),batch):parts.append(model(x[a:a+batch]).numpy().astype(float)*scale+mean)
    return np.concatenate(parts)


def trial(data,folds,labels,bases,kind,cfg,seeds,max_epochs,folder,patience=12,min_epochs=16):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    summary_path=folder/'summary.json';resume_path=folder/'resume.pt'
    prepared=[fold_tensors(data,labels,a,b,bases[k] if bases is not None else None)
              for k,(a,b) in enumerate(folds)]
    members=[]
    for k,f in enumerate(prepared):
        for seed in seeds:
            seed_everything(seed);model=model_for(data,cfg,kind)
            optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay,foreach=True)
            members.append(dict(model=model,optimizer=optimizer,fold=k,seed=seed))
    history=[];predictions=[[] for f in prepared];epoch=0;best=float('inf');meaningful_best=float('inf');best_epoch=0;bad=0
    if resume_path.exists():
        saved=torch.load(resume_path,map_location='cpu',weights_only=False)
        assert saved['config']==asdict(cfg) and saved['seeds']==seeds and saved['kind']==kind
        history=saved['history'];predictions=saved['predictions'];epoch=saved['epoch']
        best=saved['best'];meaningful_best=saved.get('meaningful_best',best);best_epoch=saved['best_epoch'];bad=saved['bad']
        for m,s in zip(members,saved['members'],strict=True):
            m['model'].load_state_dict(s['model']);m['optimizer'].load_state_dict(s['optimizer'])
        if saved['stopped_by_patience'] or epoch>=max_epochs:return json.loads(summary_path.read_text())
    stopped=False;started=time.perf_counter()
    for epoch in range(epoch+1,max_epochs+1):
        fold_predictions=[[] for f in prepared];losses=[]
        for m in members:
            f=prepared[m['fold']]
            losses.append(train_epoch(m['model'],m['optimizer'],f,cfg,m['seed'],epoch))
            fold_predictions[m['fold']].append(predict(m['model'],f['validation_x'],f['ym'],f['ys'],cfg.batch)+f['base'])
        count=sum(len(f['actual']) for f in prepared);total=0.
        for k,(f,ps) in enumerate(zip(prepared,fold_predictions,strict=True)):
            p=np.mean(ps,axis=0);predictions[k].append(p)
            total+=float(np.sum((p-f['actual'])**2))
        score=total/count
        # Selection uses the exact minimum; the patience tolerance is solely a
        # computation/convergence rule and does not change the winning epoch.
        meaningful=score<meaningful_best*(1.-1e-5)
        if meaningful:meaningful_best=score
        if score<best:best=score;best_epoch=epoch
        bad=0 if meaningful else bad+1
        history.append(dict(epoch=epoch,pooled_validation_return_mse=score,mean_training_loss=float(np.mean(losses))))
        stopped=epoch>=min_epochs and bad>=patience
        summary=dict(config=asdict(cfg),config_id=config_id(cfg),kind=kind,seeds=seeds,
            epochs_completed=epoch,epochs=best_epoch,pooled_validation_return_mse=best,
            stopped_by_patience=stopped,requested_budget=max_epochs,
                unresolved_epoch_boundary=not stopped,
            validation_n=count,folds=len(folds),criterion='pooled MSE of the seed-mean validation return forecast')
        if stopped or epoch==max_epochs or epoch%4==0:
            saved=dict(config=asdict(cfg),kind=kind,seeds=seeds,epoch=epoch,
                best=best,meaningful_best=meaningful_best,best_epoch=best_epoch,bad=bad,stopped_by_patience=stopped,
                history=history,predictions=predictions,
                members=[dict(model=m['model'].state_dict(),optimizer=m['optimizer'].state_dict()) for m in members])
            temporary=folder/'resume.tmp.pt';torch.save(saved,temporary);temporary.replace(resume_path)
            write_json(summary_path,summary)
            write_json(folder/'history.json',history)
        if stopped:break
    for k,f in enumerate(prepared,1):
        np.savez_compressed(folder/f'fold{k}_predictions.npz',target_indices=np.arange(f['a'],f['b']),
                            actual_return=f['actual'],forecast_by_epoch=np.asarray(predictions[k-1]))
    summary['latest_stage_runtime_seconds']=time.perf_counter()-started;write_json(summary_path,summary)
    return summary


def search(data,folds,labels,bases,kind,folder,legacy=None,fixed_capacity=False,
           candidates=24,screen_epochs=4,promote=6,finalists=3,refinement_rounds=6):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    completed=folder/'selected.json'
    if completed.exists():return json.loads(completed.read_text())
    configs=candidate_configs(kind,candidates,7525,legacy,fixed_capacity)
    config_by_id={config_id(c):c for c in configs};records=[]
    def run(c,seeds,budget,stage):
        name=config_id(c)+'_seeds'+'-'.join(map(str,seeds))
        result=trial(data,folds,labels,bases,kind,c,seeds,budget,folder/'trials'/name)
        records.append(dict(stage=stage,**result));write_json(folder/'search_records.json',records)
        print(data.target if hasattr(data,'target') else data.features[data.target_index],kind,stage,
              len(records),'epoch',result['epochs'],'MSE',result['pooled_validation_return_mse'],flush=True)
        return result
    screened=[run(c,[42],screen_epochs,'screen') for c in configs]
    survivors=sorted(screened,key=lambda r:r['pooled_validation_return_mse'])[:promote]
    # The original training-CV champion always gets a full budget, independent
    # of its ranking after a very short screen.
    if legacy:
        champion=config_id(configs[0])
        if champion not in {r['config_id'] for r in survivors}:survivors.append(next(r for r in screened if r['config_id']==champion))
    promoted=[run(config_by_id[r['config_id']],[42],32,'promoted') for r in survivors]
    shortlisted=sorted(promoted,key=lambda r:r['pooled_validation_return_mse'])[:finalists]
    if legacy and champion not in {r['config_id'] for r in shortlisted}:
        shortlisted.append(next(r for r in promoted if r['config_id']==champion))
    final_rows=[]
    def confirm(c,stage):
        r=run(c,[42,43,44],128,stage)
        budget=128
        while r['unresolved_epoch_boundary'] and not r['stopped_by_patience'] and budget<512:
            budget*=2;r=run(c,[42,43,44],budget,stage+'_epoch_extension')
        return r
    for r in shortlisted:final_rows.append(confirm(config_by_id[r['config_id']],'ensemble_final'))
    best=min(final_rows,key=lambda r:r['pooled_validation_return_mse']);no_improvement=0
    for round_index in range(refinement_rounds):
        neighbors=local_candidates(SearchConfig(**best['config']),kind,4,8000+round_index,fixed_capacity)
        fresh=[]
        for c in neighbors:
            config_by_id[config_id(c)]=c;fresh.append(run(c,[42],32,f'local_screen_{round_index+1}'))
        for r in sorted(fresh,key=lambda r:r['pooled_validation_return_mse'])[:2]:
            final_rows.append(confirm(config_by_id[r['config_id']],f'local_ensemble_{round_index+1}'))
        new=min(final_rows,key=lambda r:r['pooled_validation_return_mse'])
        relative=(best['pooled_validation_return_mse']-new['pooled_validation_return_mse'])/best['pooled_validation_return_mse']
        no_improvement=no_improvement+1 if relative<=1e-4 else 0;best=new
        if no_improvement>=2:break
    result=dict(**best,independently_tuned=True,fixed_capacity=fixed_capacity,
        distinct_configurations=len(config_by_id),ensemble_finalists=len(final_rows),
        screening='all four forward folds, seed42; promotion 24->6->3; legacy champion forced through',
        final_selection='minimum pooled four-fold MSE of three-seed ensemble among fully evaluated finalists',
        local_refinement_rounds=round_index+1 if refinement_rounds else 0,
        local_convergence=no_improvement>=2,global_optimality_proved=False,
        fully_evaluated_finalists=[dict(config=r['config'],epochs=r['epochs'],
            pooled_validation_return_mse=r['pooled_validation_return_mse'],config_id=r['config_id'],
            unresolved_epoch_boundary=r['unresolved_epoch_boundary']) for r in final_rows])
    write_json(completed,result)
    return result


def final_fit(data,labels,split,cfg,kind,epochs,seed,path,selection):
    prepared=fold_tensors(data,labels,split,len(data.dates))
    seed_everything(seed);model=model_for(data,cfg,kind)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay,foreach=True)
    history=[]
    for e in range(1,epochs+1):history.append(dict(epoch=e,training_loss=train_epoch(model,optimizer,prepared,cfg,seed,e)))
    p=predict(model,prepared['validation_x'],prepared['ym'],prepared['ys'],cfg.batch)
    torch.save(dict(state_dict=model.state_dict(),parameters=prepared['parameters'],config=asdict(cfg),
                    selection=selection,kind=kind,features=data.features,target_index=data.target_index,
                    lookback=96,seed=seed,history=history),path)
    return p
