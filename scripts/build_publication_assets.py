"""Generate direction-accuracy intervals and figures from verified predictions."""
from pathlib import Path
import json,subprocess,sys
import numpy as np
import pandas as pd
from gold_forecasting.data import ASSETS,write_json
from scripts.train_models import ROOT,targets

def main():
    assert json.loads((ROOT/'verification.json').read_text())['status']=='passed'
    rng=np.random.default_rng(42);rows=[]
    for asset in targets():
        f=pd.read_csv(ROOT/asset/'test_predictions.csv');n=len(f);block=int(np.ceil(n**(1/3)))
        for model in ['VCT','Ridge VAR','CNN-iTransformer']:
            correct=(np.sign(f.actual_return.values)==np.sign(f['return::'+model].values)).astype(float)
            starts=rng.integers(0,n,size=(2000,int(np.ceil(n/block))))
            ix=((starts[:,:,None]+np.arange(block))%n).reshape(2000,-1)[:,:n]
            low,high=np.quantile(correct[ix].mean(1)*100,[.025,.975])
            rows.append(dict(target=asset,asset_name=ASSETS[asset][0],model=model,direction_percent=100*correct.mean(),
                             moving_block_low_percent=low,moving_block_high_percent=high,block_length=block,replicates=2000,seed=42))
    pd.DataFrame(rows).to_csv(ROOT/'direction_block_intervals.csv',index=False)
    subprocess.run([sys.executable,'-m','scripts.generate_figures'],check=True)
    write_json(Path('outputs/publication/presentation_manifest.json'),dict(status='generated_pending_visual_QA',
               figure_count=18,asset_count=8,model_rows=128,input_series=14,source='verified refit of saved configurations'))

if __name__=='__main__':main()
