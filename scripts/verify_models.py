"""Reload new checkpoints and independently check paired forecast metrics."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from gold_forecasting.data import prepare,sha256,write_json
from scripts.train_models import ROOT,RISK,LOG,targets,HYBRIDS

def check_asset(asset):
    import torch,joblib
    from gold_forecasting.neural import SearchConfig,model_for,predict
    from gold_forecasting.svr import design
    from gold_forecasting.models import VARFit
    d=prepare('data/raw/stock_prices.xlsx',asset,'2016-06-17','2026-06-17','data/supplemental');split=int(.75*len(d.dates))
    out=ROOT/asset;frame=pd.read_csv(out/'test_predictions.csv');table=pd.read_csv(out/'main_metrics.csv')
    saved=json.loads((out/'frozen_selection.json').read_text());original=json.loads((Path('config/parameters')/f'{asset}.json').read_text())
    assert saved['neural_and_classical']==original['neural_and_classical']
    assert len(d.features)==14 and len(frame)==len(d.dates)-split and len(table)==16
    assert np.array_equal(frame.date,d.dates[split:].strftime('%Y-%m-%d'))
    np.testing.assert_allclose(frame.actual_return,d.returns[split:],atol=1e-15,rtol=0)
    np.testing.assert_allclose(frame.actual_close,d.price[split:],atol=1e-10,rtol=0)
    np.testing.assert_allclose(frame.previous_close,d.price[split-1:-1],atol=1e-10,rtol=0)
    ix=[d.features.index(c) for c in saved['var_features']];own=ix.index(d.target_index);x=d.X[:,ix].astype(float)
    maximum=0.;weights=0;ridge=None
    for filename,name in [('ridge_var.npz','Ridge VAR'),('ols_var.npz','OLS VAR')]:
        with np.load(out/filename) as z:
            fit=VARFit(int(z['lag']),float(z['alpha']),z['mean'],z['scale'],z['beta'],int(z['train_end']))
        assert fit.train_end==split
        p=fit.predict(x,np.arange(split,len(d.dates)))[:,own]
        np.testing.assert_allclose(p,frame['return::'+name],rtol=1e-11,atol=1e-12)
        if name=='Ridge VAR':ridge=p
        weights+=1
    for file in out.glob('*_seed*.pt'):
        if file.name.startswith('._'):continue
        m=torch.load(file,map_location='cpu',weights_only=False);name,seed=file.stem.rsplit('_seed',1);name=name.replace('_',' ')
        ch=saved['neural_and_classical'][name];assert m['features']==d.features and m['config']==ch['config']
        assert m['selection']['epochs']==ch['epochs']==len(m['history'])
        par=m['parameters'];np.testing.assert_allclose(par['x_mean'],d.X[:split].mean(0),rtol=0,atol=1e-10)
        np.testing.assert_allclose(par['x_std'],np.maximum(d.X[:split].std(0),1e-6),rtol=0,atol=1e-10)
        z=torch.tensor((d.X-par['x_mean'])/par['x_std'],dtype=torch.float32)
        win=z.unfold(0,96,1).permute(0,2,1)[split-96:len(d.dates)-96].contiguous()
        cfg=SearchConfig(**m['config']);net=model_for(d,cfg,m['kind']);net.load_state_dict(m['state_dict'])
        p=predict(net,win,par['target_mean'],par['target_std'],cfg.batch)
        expected=np.load(out/f'{file.stem}_prediction.npy');err=float(np.max(abs(p-expected)));maximum=max(maximum,err)
        assert err<=1e-11,(asset,file.name,err)
        p=p+ridge if name in HYBRIDS else p
        np.testing.assert_allclose(p,frame[f'return::{name}::seed{seed}'],rtol=1e-11,atol=1e-12);weights+=1
    m=joblib.load(out/'SVR_seed42.joblib');assert m['features']==d.features and m['model'].fit_status_==0
    _,_,test,par=design(d,split,len(d.dates));p=m['model'].predict(test)*par['target_std']+par['target_mean']
    np.testing.assert_allclose(p,frame['return::SVR'],rtol=1e-11,atol=1e-12);weights+=1
    checks=[]
    for row in table.itertuples():
        p=frame['return::'+row.model].to_numpy();price=d.price[split-1:-1]*np.exp(p)
        seedcols=[c for c in frame if c.startswith(f'return::{row.model}::seed')]
        np.testing.assert_allclose(p,frame[seedcols].mean(axis=1),rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(price,frame['price::'+row.model],rtol=1e-12,atol=1e-10)
        er=price-d.price[split:];ret=p-d.returns[split:]
        fresh={'return_mae':np.mean(abs(ret)),'return_rmse':np.sqrt(np.mean(ret**2)),
               'price_mae':np.mean(abs(er)),'price_rmse':np.sqrt(np.mean(er**2)),
               'price_r2':1-np.sum(er**2)/np.sum((d.price[split:]-np.mean(d.price[split:]))**2),
               'price_mape_percent':100*np.mean(abs(er/d.price[split:])),
               'direction_accuracy_percent':100*np.mean(np.sign(p)==np.sign(d.returns[split:]))}
        assert all(np.isclose(v,getattr(row,k),rtol=1e-10,atol=1e-12) for k,v in fresh.items()),(asset,row.model)
        checks.append(dict(target=asset,model=row.model,verified_metrics=len(fresh)))
    np.testing.assert_array_equal(frame['return::Without VAR'],frame['return::CNN-iTransformer'])
    np.testing.assert_array_equal(frame['return::Previous close'],np.zeros(len(frame)))
    pd.DataFrame(checks).to_csv(out/'metric_verification.csv',index=False)
    cv=pd.read_csv(out/'vct_forward_validation_predictions.csv')
    cvsaved=json.loads((out/'vct_revalidation.json').read_text())
    assert cvsaved['epochs']==original['neural_and_classical']['VCT']['epochs']
    assert cvsaved['config']==original['neural_and_classical']['VCT']['config'] and cvsaved['features']==d.features
    assert cv.date.max()<str(d.dates[split].date()) and cv.fold.nunique()==4
    np.testing.assert_allclose(np.mean((cv.actual_return-cv.predicted_return)**2),cvsaved['pooled_validation_return_mse'],rtol=1e-10,atol=1e-12)
    write_json(out/'checkpoint_verification.json',dict(status='passed',fitted_files=weights,maximum_prediction_difference=maximum,
               feature_count=14,metric_rows=16,configurations_and_epochs_match_saved_parameters=True))
    print('Verified',asset,weights,'fitted files',flush=True)
    return weights

def check_risk():
    import torch,joblib
    from gold_forecasting.risk import TARGET,PANEL,from_dict,RiskEncoder,tensors,probabilities
    from gold_forecasting.neural_panel_risk import eligible_rows,training_scaler,classification_metrics
    from gold_forecasting.logistic_panel_risk import risk_features
    from gold_forecasting.data import market_availability
    records={}
    for a in [TARGET]+PANEL:
        d=prepare('data/raw/stock_prices.xlsx',a,'2016-06-17','2026-06-17','data/supplemental')
        records[a]=dict(data=d,label=(np.expm1(d.returns)<=-.05).astype(int),available=market_availability(d.dates,a))
    d=records[TARGET]['data'];split=int(.75*len(d.dates));cutoff=records[TARGET]['available'][split-1]
    saved=json.loads(Path('config/parameters/risk_models.json').read_text());f=pd.read_csv(RISK/'risk_predictions.csv');table=pd.read_csv(RISK/'risk_metrics.csv');preds={}
    assert len(d.features)==14
    for prefix,name in [('transfer','Panel pretrained + target finetuned'),('scratch','Target-only CNN-iTransformer')]:
        values=[];ch=saved['models'][name];cfg=from_dict(ch['config'])
        eligible,_=eligible_rows(records,PANEL if prefix=='transfer' else [TARGET],cutoff,96);mean,scale=training_scaler(records,eligible)
        for seed in [42,43,44]:
            ck=torch.load(RISK/f'{prefix}_seed{seed}.pt',map_location='cpu',weights_only=False)
            assert ck['features']==d.features and ck['config']==ch['config'] and len(ck['training_history'])==ch['epochs']
            np.testing.assert_allclose(ck['mean'],mean,rtol=0,atol=1e-10);np.testing.assert_allclose(ck['scale'],scale,rtol=0,atol=1e-10)
            assert len(ck['pretraining_history'])==(cfg.pretrain_epochs if prefix=='transfer' else 0)
            model=RiskEncoder(14,96,0,cfg.network,'standalone');model.load_state_dict(ck['state_dict'])
            test=tensors(records,[(TARGET,i) for i in range(split,len(d.dates))],mean,scale)
            values.append(probabilities(model,test,cfg.network.batch))
        p=np.mean(values,axis=0);np.testing.assert_allclose(p,f['probability::'+name],rtol=1e-11,atol=1e-12);preds[name]=p
    m=joblib.load(LOG/'panel_logistic.joblib');p=m.predict_proba(risk_features(d,96)[split-96:])[:,1]
    np.testing.assert_allclose(p,pd.read_csv(LOG/'risk_predictions.csv').predicted_probability,rtol=1e-11,atol=1e-12);preds['Pooled Logistic']=p
    preds['Target training prevalence']=np.full(len(p),records[TARGET]['label'][96:split].mean())
    actual=records[TARGET]['label'][split:]
    for row in table.itertuples():
        name=row.model.replace(' (fixed threshold 0.5)','');met=classification_metrics(actual,preds[name],row.decision_threshold)
        for k in ['brier','roc_auc','average_precision','recall','f1','predicted_positive_count']:
            assert np.isclose(met[k],getattr(row,k),rtol=1e-10,atol=1e-12),(row.model,k)
    write_json(RISK/'checkpoint_verification.json',dict(status='passed',fitted_files=7,metric_rows=6,feature_count=14))
    print('Verified risk checkpoints and metrics',flush=True)
    return 7

if __name__=='__main__':
    import torch
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset',choices=targets());p.add_argument('--risk',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.asset:check_asset(a.asset)
    elif a.risk:check_risk()
    else:
        n=sum(check_asset(t) for t in targets())+check_risk()
        write_json(ROOT/'verification.json',dict(status='passed',fitted_model_files=n,asset_count=8,metric_rows=128,risk_metric_rows=6,
                   feature_count=14,verifier_sha256=sha256(__file__)))
