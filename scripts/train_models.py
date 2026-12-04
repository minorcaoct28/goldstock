"""Refit the retained families using frozen, previously selected parameters.

No new parameter search, epoch selection, threshold selection or test-based tuning.
The reduced input schema requires fresh fitting; original validation optima are
historical provenance, not evidence of optimality under the new input schema.
"""
from pathlib import Path
import argparse,json,os,subprocess,sys,time
import numpy as np
import pandas as pd
from gold_forecasting.data import ASSETS,prepare,chronological_split,export_audit,sha256,write_json

ROOT=Path('outputs/forecasts')
RISK=Path('outputs/risk')
LOG=Path('outputs/logistic_risk')
SEEDS=[42,43,44]
HYBRIDS={'VCT','Retuned fixed-capacity VCT','Fixed VCT','Without CNN','Without iTransformer','Controlled Without CNN','Controlled Without iTransformer'}
KINDS={'VCT':'full','Retuned fixed-capacity VCT':'full','Fixed VCT':'full','CNN-iTransformer':'standalone','LSTM':'lstm','Without CNN':'without_cnn','Without iTransformer':'without_itransformer','Controlled Without VAR':'standalone','Controlled Without CNN':'without_cnn','Controlled Without iTransformer':'without_itransformer'}

def targets():
    s=json.loads(Path('config/assets.json').read_text());return s['gold_stocks']+s['additional_instruments']

def read(p):return json.loads(Path(p).read_text())

def setup():
    ROOT.mkdir(parents=True,exist_ok=True)
    training_sources=['scripts/train_models.py','gold_forecasting/data.py','gold_forecasting/models.py',
                      'gold_forecasting/evaluation.py','gold_forecasting/neural.py','gold_forecasting/svr.py',
                      'gold_forecasting/risk.py','gold_forecasting/neural_panel_risk.py','gold_forecasting/logistic_panel_risk.py']
    sources={name:sha256(name) for name in training_sources}
    manifest=dict(configuration=dict(data='data/raw/stock_prices.xlsx',start='2016-06-17',end='2026-06-17',lookback=96,
                  train_fraction=.75,folds=4,seeds=SEEDS,targets=targets(),input_series=14,
                  mode='refit_saved_best_parameters',test_metrics_used_for_search=False),
                  data_sha256=sha256('data/raw/stock_prices.xlsx'),code_sha256=sources,
                  supplemental_manifest_sha256=sha256('data/supplemental/manifest.json'),
                  calendar_manifest_sha256=sha256('data/calendars/manifest.json'),
                  parameters_sha256={p.name:sha256(p) for p in Path('config/parameters').glob('*.json')},
                  global_optimality_proved=False,parameters_reoptimized_for_reduced_input_schema=False)
    p=ROOT/'run_manifest.json'
    if p.exists() and read(p)!=manifest:raise ValueError('Code/input/settings changed; use a fresh output root.')
    write_json(p,manifest)

def load_data(asset):
    d=prepare('data/raw/stock_prices.xlsx',asset,'2016-06-17','2026-06-17','data/supplemental')
    assert len(d.features)==14
    return d

def refit_var(d,split,folds,chosen,out):
    from gold_forecasting.models import fit_var
    ix=[d.features.index(c) for c in chosen['var_features']];own=ix.index(d.target_index)
    values=d.X[:,ix].astype(float);stages=chosen['var_stages']
    residual=np.full(split,np.nan);pq=np.full(split,np.nan)
    prefixes={r['train_rows']:r for r in stages if r['stage'].startswith('prequential_')}
    current=None
    for t in range(96,split):
        if t in prefixes:current=prefixes[t]
        assert current is not None and current['train_rows']<=t
        fitted=fit_var(values,t,current['lag'],current['alpha'])
        pq[t]=fitted.predict(values,np.array([t]))[0,own];residual[t]=d.returns[t]-pq[t]
    bases=[]
    for k,(a,b) in enumerate(folds,1):
        ch=next(r for r in stages if r['stage']==f'fold_{k}')
        assert ch['train_rows']==a
        fitted=fit_var(values,a,ch['lag'],ch['alpha'])
        bases.append(fitted.predict(values,np.arange(a,b))[:,own])
    forecasts={}
    for key,name in [('final_var','Ridge VAR'),('ols_var','OLS VAR')]:
        ch=chosen[key];f=fit_var(values,split,ch['lag'],ch['alpha'])
        f.save(out/('ridge_var.npz' if key=='final_var' else 'ols_var.npz'))
        forecasts[name]=f.predict(values,np.arange(split,len(d.dates)))[:,own]
    np.savez_compressed(out/'training_labels_and_fold_bases.npz',residual=residual,prequential=pq,
                        **{f'fold{k}':p for k,p in enumerate(bases,1)})
    pd.DataFrame(dict(date=d.dates[96:split],fit_last_date=d.dates[95:split-1],actual_return=d.returns[96:split],prequential_var=pq[96:],residual=residual[96:])).to_csv(out/'prequential_residuals.csv',index=False)
    return residual,forecasts

def asset_job(asset):
    import torch,joblib
    from gold_forecasting.neural import SearchConfig,final_fit
    from gold_forecasting.svr import design,estimator
    from gold_forecasting.evaluation import metrics
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out=ROOT/asset;out.mkdir(parents=True,exist_ok=True)
    if (out/'completion.json').exists():return
    started=time.perf_counter();d=load_data(asset);split,folds=chronological_split(len(d.dates),.75,96,4)
    export_audit(d,out);chosen=read(Path('config/parameters')/f'{asset}.json')
    frozen=dict(chosen,criterion='Reuse previously training-validation-selected configuration and epoch; no new search.',
                features=d.features,feature_count=14,repeated_final_seeds=SEEDS)
    write_json(out/'frozen_selection.json',frozen)
    part=dict(target=asset,usable_rows=len(d.dates),train_rows=split,train_windows=split-96,test_rows=len(d.dates)-split,
              lookback=96,train_fraction=.75,training_start=str(d.dates[0].date()),training_end=str(d.dates[split-1].date()),
              test_start=str(d.dates[split].date()),test_end=str(d.dates[-1].date()),validation=[dict(fold=k,train_end_index=a-1,
              train_end=str(d.dates[a-1].date()),validation_start=str(d.dates[a].date()),validation_end=str(d.dates[b-1].date())) for k,(a,b) in enumerate(folds,1)])
    write_json(out/'partition.json',part)
    residual,var=refit_var(d,split,folds,chosen,out);n=len(d.dates)-split
    sign=float(np.sign(pd.Series(np.sign(d.returns[96:split])).mode().iloc[0]))
    allp={'Previous close':[np.zeros(n)],'Training majority direction':[np.full(n,sign*np.median(np.abs(d.returns[96:split])))],
          'Ridge VAR':[var['Ridge VAR']],'OLS VAR':[var['OLS VAR']]}
    settings=chosen['neural_and_classical']
    for name,ch in settings.items():
        if name=='Without VAR':continue
        stem=name.replace(' ','_');file=out/f'{stem}_final_predictions.npz'
        if file.exists():
            with np.load(file) as z:values=z['forecast_by_seed']
        elif name=='SVR':
            x,y,test,params=design(d,split,len(d.dates));m=estimator('SVR',ch['config']);m.fit(x,y)
            assert m.fit_status_==0,'SVR did not converge'
            values=np.array([m.predict(test).astype(float)*params['target_std']+params['target_mean']])
            joblib.dump(dict(model=m,parameters=params,selection=ch,features=d.features,lookback=96,seed=42),out/'SVR_seed42.joblib')
            np.savez_compressed(file,forecast_by_seed=values)
        else:
            labels=residual if name in HYBRIDS else d.returns;values=[]
            for seed in SEEDS:
                path=out/f'{stem}_seed{seed}.pt';pfile=out/f'{stem}_seed{seed}_prediction.npy'
                if pfile.exists() and path.exists():p=np.load(pfile)
                else:
                    p=final_fit(d,labels,split,SearchConfig(**ch['config']),KINDS[name],ch['epochs'],seed,path,ch)
                    np.save(pfile,p)
                values.append(p)
            values=np.array(values);np.savez_compressed(file,forecast_by_seed=values)
        allp[name]=values+var['Ridge VAR'] if name in HYBRIDS else values
        print(asset,name,'completed',flush=True)
    allp['Without VAR']=allp['CNN-iTransformer']
    np.savez_compressed(out/'Without_VAR_final_predictions.npz',forecast_by_seed=np.array(allp['Without VAR']))
    frame=pd.DataFrame(dict(date=d.dates[split:].strftime('%Y-%m-%d'),previous_date=d.dates[split-1:-1].strftime('%Y-%m-%d'),
                           previous_close=d.price[split-1:-1],actual_close=d.price[split:],actual_return=d.returns[split:]))
    table=[];seedrows=[]
    for name,values in allp.items():
        p=np.mean(values,axis=0);met,price=metrics(d.returns[split:],p,d.price[split-1:-1],d.price[split:])
        table.append(dict(target=asset,model=name,aggregation='deterministic' if len(values)==1 else 'three-seed mean return',**met))
        frame['return::'+name]=p;frame['price::'+name]=price
        for seed,p in zip([42] if len(values)==1 else SEEDS,values,strict=True):
            frame[f'return::{name}::seed{seed}']=p
            seedrows.append(dict(model=name,seed=seed,**metrics(d.returns[split:],p,d.price[split-1:-1],d.price[split:])[0]))
    assert len(table)==16
    frame.to_csv(out/'test_predictions.csv',index=False);pd.DataFrame(table).to_csv(out/'main_metrics.csv',index=False)
    pd.DataFrame(seedrows).to_csv(out/'metrics_by_seed.csv',index=False)
    write_json(out/'report.json',dict(status='completed',target=asset,partition=part,feature_count=14,selection=frozen,metrics=table,
               runtime_seconds=time.perf_counter()-started,source_sha256=sha256('data/raw/stock_prices.xlsx'),
               limitations=['Configurations are inherited from prior validation; not reoptimized for reduced input schema.',
                            'Historical test interval was previously viewed; it is not an unseen confirmation sample.']))
    write_json(out/'completion.json',dict(status='completed',runtime_seconds=time.perf_counter()-started,models=16))

def risk_job():
    import torch,joblib
    from gold_forecasting.risk import TARGET,PANEL,fit_final
    from gold_forecasting.data import market_availability
    from gold_forecasting.neural_panel_risk import classification_metrics
    from gold_forecasting.logistic_panel_risk import risk_features,panel_before
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    RISK.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    if (RISK/'completion.json').exists():return
    saved=read('config/parameters/risk_models.json');records={}
    for a in [TARGET]+PANEL:
        d=load_data(a);records[a]=dict(data=d,label=(np.expm1(d.returns)<=-.05).astype(int),available=market_availability(d.dates,a))
    d=records[TARGET]['data'];split,folds=chronological_split(len(d.dates),.75,96,4)
    write_json(RISK/'frozen_selection.json',dict(models=saved['models'],source_feature_count=15,feature_count=14,
               training_cutoff_utc=str(market_availability(d.dates[split-1:split],TARGET)[0]),
               threshold_policy='Reuse saved training-validation threshold; no test threshold tuning.'))
    rows=[];frame=pd.DataFrame(dict(date=d.dates[split:],actual_risk_label=records[TARGET]['label'][split:],observed_simple_price_change=np.expm1(d.returns[split:])))
    for transfer,name in [(True,'Panel pretrained + target finetuned'),(False,'Target-only CNN-iTransformer')]:
        ch=saved['models'][name];p,a,_,_=fit_final(records,ch,transfer,split,RISK)
        for suffix,threshold in [('',ch['selected_threshold']),(' (fixed threshold 0.5)',.5)]:
            rows.append(dict(model=name+suffix,decision_threshold=threshold,**classification_metrics(a,p,threshold)))
        frame['probability::'+name]=p;frame['predicted::'+name]=p>=ch['selected_threshold'];print(name,'completed',flush=True)
    prev=float(records[TARGET]['label'][96:split].mean());a=records[TARGET]['label'][split:]
    rows.append(dict(model='Target training prevalence',decision_threshold=.5,**classification_metrics(a,np.full(len(a),prev),.5)))
    frame['training_prevalence_probability']=prev;frame.to_csv(RISK/'risk_predictions.csv',index=False)
    lr={n:dict(x=risk_features(r['data'],96),y=r['label'][96:],outcome_available_utc=r['available'][96:]) for n,r in records.items()}
    cutoff=market_availability(d.dates[split-1:split],TARGET)[0];x,y=panel_before(lr,cutoff)
    ch=saved['logistic'];cfg=ch['config'];m=make_pipeline(StandardScaler(),LogisticRegression(**cfg,
          solver='lbfgs' if cfg['penalty']=='l2' else 'liblinear',max_iter=10000,random_state=42));m.fit(x,y)
    assert int(np.max(m[-1].n_iter_))<10000
    joblib.dump(m,LOG/'panel_logistic.joblib');write_json(LOG/'selected.json',ch)
    p=m.predict_proba(lr[TARGET]['x'][split-96:])[:,1]
    pd.DataFrame(dict(date=d.dates[split:],actual_risk_label=a,predicted_probability=p,predicted_risk=p>=ch['selected_threshold'])).to_csv(LOG/'risk_predictions.csv',index=False)
    met=classification_metrics(a,p,ch['selected_threshold']);write_json(LOG/'report.json',dict(status='completed',**met))
    rows.append(dict(model='Pooled Logistic',decision_threshold=ch['selected_threshold'],**met))
    pd.DataFrame(rows).to_csv(RISK/'risk_metrics.csv',index=False)
    write_json(RISK/'report.json',dict(status='completed',metrics=rows,feature_count=14,parameters_reused=True))
    write_json(RISK/'completion.json',dict(status='completed',models=6))

def combine():
    tables=[];parts=[]
    for asset in targets():
        out=ROOT/asset;assert (out/'completion.json').exists(),asset
        tables.append(pd.read_csv(out/'main_metrics.csv'));parts.append(dict(**read(out/'partition.json'),asset_name=ASSETS[asset][0]))
    pd.concat(tables,ignore_index=True).to_csv(ROOT/'all_assets_metrics.csv',index=False)
    pd.concat(tables,ignore_index=True).to_csv(ROOT/'publication_main_metrics.csv',index=False)
    pd.DataFrame(parts).drop(columns=['validation']).to_csv(ROOT/'publication_partitions.csv',index=False)
    if (RISK/'risk_metrics.csv').exists():pd.read_csv(RISK/'risk_metrics.csv').to_csv(ROOT/'publication_risk_metrics.csv',index=False)
    write_json(ROOT/'run_summary.json',dict(status='completed',asset_count=8,metric_rows=128,input_series=14,
               parameters_reused=True,parameters_reoptimized_for_reduced_input_schema=False))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset',choices=targets());p.add_argument('--risk',action='store_true')
    p.add_argument('--workers',type=int,default=2);p.add_argument('--combine-only',action='store_true');a=p.parse_args()
    if a.asset:asset_job(a.asset);return
    if a.risk:risk_job();return
    if a.combine_only:combine();return
    setup();jobs=[('asset_'+t,[sys.executable,'-m','scripts.train_models','--asset',t]) for t in targets()]+[('risk',[sys.executable,'-m','scripts.train_models','--risk'])]
    active={};done=[];failed=[]
    while jobs or active:
        while jobs and len(active)<a.workers:
            name,cmd=jobs.pop(0);stream=(ROOT/f'{name}.log').open('a',buffering=1)
            proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
            active[name]=(proc,stream);print('Started',name,flush=True)
        for name,(proc,stream) in list(active.items()):
            code=proc.poll()
            if code is not None:
                stream.close();del active[name];(done if code==0 else failed).append(name);print('Finished',name,code,flush=True)
        write_json(ROOT/'execution_status.json',dict(status='running' if jobs or active else 'failed' if failed else 'completed',active=list(active),pending=[n for n,_ in jobs],completed=done,failed=failed))
        if jobs or active:time.sleep(3)
    if failed:raise RuntimeError('Failed jobs: '+str(failed))
    combine()

if __name__=='__main__':main()
