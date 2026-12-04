"""Generate evaluation figures and table data from saved model predictions."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import os
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from gold_forecasting.data import prepare, ASSETS
from gold_forecasting.models import VARFit

ROOT = Path(os.environ.get('ITRANS_FORMAL_ROOT','outputs/forecasts'))
OUT = Path(os.environ.get('ITRANS_PAPER_OUT','outputs/publication'))
FIG = OUT/'figures'
TABLE = OUT/'tables'
BLUE, ORANGE, TEAL, INK, GRAY = '#24577b', '#b56a2e', '#397f79', '#25313b', '#71808b'
TARGETS = ['600547.SS','601899.SS','600489.SS','600988.SS','NEM','02899.HK','601857.SS','510300.SS']
MAIN = ['Previous close','Ridge VAR','OLS VAR','Training majority direction','VCT','Retuned fixed-capacity VCT','Fixed VCT','CNN-iTransformer','LSTM','SVR']
ABLATION = ['VCT','Without VAR','Without CNN','Without iTransformer']
CONTROL = ['VCT','Controlled Without VAR','Controlled Without CNN','Controlled Without iTransformer']
ALL_MODELS = MAIN+ABLATION[1:]+CONTROL[1:]
SHORT = {'Retuned fixed-capacity VCT':'Retuned preset-width VCT','Controlled Without VAR':'Controlled w/o VAR','Controlled Without CNN':'Controlled w/o CNN','Controlled Without iTransformer':'Controlled w/o iT','Without iTransformer':'Without iT','Training majority direction':'Majority direction',
         'CNN-iTransformer':'CNN-iT','Without VAR':'Without VAR','Without CNN':'Without CNN'}
METRICS = pd.read_csv(ROOT/'publication_main_metrics.csv')
PART = pd.read_csv(ROOT/'publication_partitions.csv')
BLOCK = pd.read_csv(ROOT/'direction_block_intervals.csv')
RISKROOT = Path(os.environ.get('ITRANS_RISK_ROOT','outputs/risk'))
LOGISTICROOT = Path(os.environ.get('ITRANS_LOGISTIC_ROOT','outputs/logistic_risk'))
ITEMS = []
TABLES = []


def p_text(value):
    return 'undefined' if pd.isna(value) else '<0.0001' if value<.0001 else f'{value:.4f}'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def name(target):
    return ASSETS[target][0]


def source_predictions(target):
    return pd.read_csv(ROOT/target/'test_predictions.csv',parse_dates=['date','previous_date'])


def styled(ax, letter=None, title=None):
    ax.spines[['top','right']].set_visible(False)
    for sp in ax.spines.values():
        sp.set_color('#a8b1b8'); sp.set_linewidth(.6)
    ax.tick_params(length=3, width=.6, color='#a8b1b8')
    ax.grid(axis='y',color='#e6eaed',lw=.6,zorder=0)
    if title:
        ax.set_title((f'({letter}) ' if letter else '')+title,loc='left',pad=9,fontsize=10.5,weight='bold')


def date_axis(ax, xlabel=True):
    loc = mdates.AutoDateLocator(minticks=3,maxticks=6)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    if xlabel: ax.set_xlabel('Observed target session')
    ax.margins(x=.012)


def finish(fig, number, slug, title, caption, summary, placement, original=None):
    base = f'F{number:02d}_{slug}'
    fig.canvas.draw()
    for ext in ('png','pdf','svg'):
        fig.savefig(FIG/f'{base}.{ext}',dpi=600,facecolor='white')
    plt.close(fig)
    ITEMS.append(dict(id=f'F{number:02d}',file=base,title=title,caption=caption,summary=summary,placement=placement,
                      original_figure=original,width_mm=180,formats=['pdf','svg','png'],png_dpi=600))


def price_panel(ax, target, letter=None, xlabel=True):
    frame=source_predictions(target)
    ax.plot(frame.date,frame.actual_close,color=INK,lw=1.05,label='Observed close',zorder=4)
    ax.plot(frame.date,frame['price::VCT'],color=BLUE,lw=.9,label='VCT',alpha=.9,zorder=3)
    ax.plot(frame.date,frame['price::Previous close'],color=ORANGE,lw=.8,ls='--',label='Previous close',alpha=.8)
    styled(ax,letter,f'{name(target)}  |  n = {len(frame)}')
    ax.set_ylabel(f'Close ({ASSETS[target][3]})');date_axis(ax,xlabel)
    return frame


def box(ax,x,y,w,h,title,body,fill='#f0f5f8'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.035,rounding_size=.05',
                              fc=fill,ec='#a6b5be',lw=.75))
    ax.text(x+w/2,y+h-.22,title,ha='center',va='center',weight='bold',fontsize=10,color=BLUE)
    ax.text(x+w/2,y+.40,body,ha='center',va='center',fontsize=9.5,linespacing=1.4)


def arrow(ax,x1,y1,x2,y2):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1,color=GRAY))


def base_figures():
    cfg=json.loads((ROOT/'run_manifest.json').read_text())['configuration']
    data=prepare(cfg['data'],'600547.SS',cfg['start'],cfg['end'],'data/supplemental',90)
    report=json.loads((ROOT/'600547.SS/report.json').read_text());split=report['partition']['train_rows']
    fig,ax=plt.subplots(figsize=(7.1,4.7),layout='constrained');ax.set(xlim=(0,7.1),ylim=(0,4.7));ax.axis('off')
    content=[('Data and task','8 target assets\n14 input series\nNext observed session'),
             ('Hybrid forecast','Ridge VAR\nCNN-iTransformer\nResidual correction'),
             ('Validation','4 expanding folds\nFinal 25% holdout\n3 model seeds'),
             ('Baselines','Previous close\nSaved configurations\nPaired dates by asset'),
             ('Module evidence','Retained settings\nControlled removals\nCommon input histories'),
             ('Evaluation','Paired forecast dates\nDirection intervals\nDefined risk task')]
    for i,(title,body) in enumerate(content):
        x=.1+(i%3)*2.37;y=2.9 if i<3 else .8
        box(ax,x,y,2.12,1.45,title,body)
    for j in (0,1): arrow(ax,2.23+j*2.37,3.62,2.46+j*2.37,3.62)
    for j in range(3): arrow(ax,1.16+j*2.37,2.87,1.16+j*2.37,2.29)
    finish(fig,1,'study_design','Study design',
           'Overview of the forecasting task and evaluation design. The framework is evaluated on eight assets using availability-aware inputs, expanding-window validation, reused saved configurations, controlled component removals, and paired forecast dates within each asset.',
           'Study design and evidence structure','Methods opening',1)
    fig,ax=plt.subplots(figsize=(7.1,3.8),layout='constrained')
    ax.axvspan(data.dates[split],data.dates[-1],color='#eef3f6',label='Final holdout')
    ax.plot(data.dates,data.price,color=BLUE,lw=.85)
    ax.axvline(data.dates[split],color=ORANGE,ls='--',lw=.9)
    ax.set_ylabel('Unadjusted close (CNY)');styled(ax,title='Shandong Gold');date_axis(ax)
    ax.legend(loc='upper left',frameon=False)
    finish(fig,2,'price_history','Shandong Gold price history',
           'Supplied unadjusted closing prices of Shandong Gold on observed sessions. The shaded region is the final holdout, beginning on 22 December 2023 and ending on 17 June 2026. Missing target prices are not imputed.',
           'Shandong Gold closing prices and final test period','Data description',2)
    fig,ax=plt.subplots(figsize=(7.1,3.8),layout='constrained')
    ax.hist(data.price[:split],bins=35,color=BLUE,ec='white',lw=.4,alpha=.9)
    styled(ax,title='Shandong Gold training partition');ax.set(xlabel='Unadjusted close (CNY)',ylabel='Observed sessions')
    finish(fig,3,'training_distribution','Training price distribution',
           'Distribution of Shandong Gold unadjusted closing prices in the training partition. The plot excludes the final holdout and describes price levels rather than return normality.',
           'Training-set price distribution','Data description or supplement',3)
    z=np.load(ROOT/'600547.SS/ridge_var.npz')
    fit=VARFit(int(z['lag']),float(z['alpha']),z['mean'],z['scale'],z['beta'],int(z['train_end']))
    cols=report['selection']['var_features'];x=data.X[:,[data.features.index(c) for c in cols]]
    idx=np.arange(fit.lag,split);residual=data.returns[idx]-fit.predict(x,idx)[:,cols.index('600547.SS')]
    pd.DataFrame({'date':data.dates[idx],'training_residual':residual}).to_csv(TABLE/'training_residuals.csv',index=False)
    fig=plt.figure(figsize=(7.1,6.8),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1,1])
    ax=fig.add_subplot(gs[0,:]);ax.plot(data.dates[idx],residual*100,color=BLUE,lw=.65)
    styled(ax,'a','Training residuals');ax.set_ylabel('Log-change residual (x100)');date_axis(ax)
    ax=fig.add_subplot(gs[1,0]);q,fitline=stats.probplot(residual*100,dist='norm')
    ax.scatter(q[0],q[1],s=5,color=BLUE,alpha=.65,rasterized=True)
    ax.plot(q[0],fitline[0]*q[0]+fitline[1],color=ORANGE,lw=1)
    styled(ax,'b','Normal Q-Q plot');ax.set(xlabel='Theoretical quantile',ylabel='Residual (x100)')
    ax=fig.add_subplot(gs[1,1]);plot_acf(residual,lags=30,zero=False,ax=ax,color=BLUE)
    styled(ax,'c','Residual autocorrelation');ax.set(title='',xlabel='Lag (observed sessions)',ylabel='Autocorrelation',ylim=(-.15,.15))
    ax.set_title('(c) Residual autocorrelation',loc='left',fontsize=10.5,weight='bold')
    finish(fig,4,'var_diagnostics','Ridge VAR training diagnostics',
           'Descriptive diagnostics of residuals from the frozen Ridge VAR fitted to the Shandong Gold training partition: (a) residual time series, (b) normal Q-Q plot, and (c) residual autocorrelation. These are in-sample training diagnostics.',
           'VAR training residual diagnostics','VAR method or supplement',4)
    fig,ax=plt.subplots(figsize=(7.1,6.6),layout='constrained');ax.set(xlim=(0,7.1),ylim=(0,7.3));ax.axis('off')
    box(ax,.12,5.65,3.1,1.05,'Core VAR inputs','Target + local index\nXAUUSD + USD/CNY',fill='#faf2e9')
    box(ax,.12,3.9,3.1,1.1,'Frozen Ridge VAR','Saved lag and alpha\nTraining-only refit',fill='#faf2e9')
    box(ax,.12,2.15,3.1,1.05,'Linear branch','Next-session log change',fill='#faf2e9')
    arrow(ax,1.67,5.61,1.67,5.05);arrow(ax,1.67,3.85,1.67,3.23)
    stages=[(5.65,'Neural inputs','96-session histories\n14 input variables'),(4.25,'Shared temporal CNN',f"Two layers per variable\nSelected kernel {report['selection']['neural_and_classical']['VCT']['config']['kernel']}"),
            (2.85,'Variable attention',f"14 variable tokens\n{report['selection']['neural_and_classical']['VCT']['config']['layers']} layers / {report['selection']['neural_and_classical']['VCT']['config']['heads']} heads"),(1.45,'Target-token head','Residual log-change forecast')]
    for y,title,body in stages: box(ax,3.9,y,3.05,1.05,title,body)
    for (upper,_,_),(lower,_,_) in zip(stages,stages[1:]):arrow(ax,5.42,upper-.03,5.42,lower+1.1)
    box(ax,.12,.08,6.83,.95,'Forecast reconstruction','Predicted log change = linear + residual\nPredicted close = prior observed close x exp(predicted log change)',fill='#edf5f1')
    arrow(ax,1.67,2.1,1.67,1.08);arrow(ax,5.42,1.41,5.42,1.08)
    finish(fig,5,'architecture','Implemented VCT architecture',
           'Implemented VAR-CNN-iTransformer architecture. The Ridge VAR branch uses the target, local index, XAUUSD and USD/CNY. The neural branch processes 96 observed-session histories of 14 variables and predicts a residual correction. All preprocessing parameters and model weights are frozen during holdout evaluation.',
           'Implemented VCT model architecture','Model architecture',5)
    fig,axes=plt.subplots(3,1,figsize=(7.1,7.3),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[1.2,1,1]})
    frame=price_panel(axes[0],'600547.SS','a',xlabel=False)
    axes[0].legend(loc='upper left',ncol=3,frameon=False,fontsize=9)
    axes[1].plot(frame.date,frame['price::VCT']-frame.actual_close,color=BLUE,lw=.75,label='VCT')
    axes[1].plot(frame.date,frame['price::Ridge VAR']-frame.actual_close,color=TEAL,lw=.6,alpha=.7,label='Ridge VAR')
    axes[1].axhline(0,color=GRAY,lw=.7)
    styled(axes[1],'b','Paired closing-price forecast errors');axes[1].set_ylabel('Forecast - observed (CNY)')
    axes[1].legend(loc='upper left',ncol=2,frameon=False)
    axes[2].plot(frame.date,frame.actual_return*100,color=GRAY,lw=.65,alpha=.8,label='Observed log return')
    axes[2].plot(frame.date,frame['return::VCT']*100,color=BLUE,lw=.8,label='VCT log return')
    axes[2].axhline(0,color=INK,lw=.6);styled(axes[2],'c','Log-return forecasts and observed outcomes')
    axes[2].set_ylabel('Log return (%)');date_axis(axes[2])
    axes[2].legend(loc='upper left',ncol=2,frameon=False,fontsize=8.5)
    finish(fig,6,'shandong_forecasts','Shandong Gold held-out forecasts',
           'Shandong Gold forecasts on 599 common holdout observations from 22 December 2023 to 17 June 2026: (a) observed and reconstructed unadjusted closes, including the previous-close baseline; (b) closing-price errors for VCT and Ridge VAR; (c) VCT log-return forecasts and observed log returns. Each forecast predicts the next observed target session using information available at the preceding origin. Weights and scalers are frozen, and curves are not recursive multi-step paths. Price-level fit must be assessed alongside return-level performance.',
           'Shandong Gold closing-price forecasts, errors and log returns','Main forecasting results',6)
    risk=pd.read_csv(RISKROOT/'risk_predictions.csv',parse_dates=['date'])
    risk['origin_date']=pd.to_datetime(frame.previous_date.values)
    risk_selection=json.loads((RISKROOT/'frozen_selection.json').read_text())['models']
    events=int(risk.actual_risk_label.sum())
    for number,model,slug in [(7,'Target-only CNN-iTransformer','risk_target_only'),(8,'Panel pretrained + target finetuned','risk_panel_transfer')]:
        fig,axes=plt.subplots(2,1,figsize=(7.1,5.8),layout='constrained',gridspec_kw={'height_ratios':[1,1.4]})
        values=risk[f'probability::{model}']*100;yes=risk.actual_risk_label.eq(1)
        selected_threshold=float(risk_selection[model]['selected_threshold'])
        axes[0].plot(risk.origin_date,values,color=BLUE,lw=1)
        axes[0].axhline(50,color=ORANGE,ls='--',lw=1,label='Fixed alarm threshold (50%)')
        axes[0].axhline(selected_threshold*100,color=TEAL,lw=1,label=f'CV-selected threshold ({selected_threshold*100:.2f}%)')
        axes[0].set(ylim=(0,100),ylabel='Risk probability (%)');styled(axes[0],'a','Decision scale');date_axis(axes[0]);axes[0].legend(frameon=False,loc='upper left')
        axes[1].plot(risk.origin_date,values,color=BLUE,lw=1,label='Seed-mean probability')
        axes[1].scatter(risk.loc[yes,'origin_date'],values[yes],marker='v',s=34,color=ORANGE,zorder=4,label='Observed next-session decline >=5%')
        axes[1].axhline(selected_threshold*100,color=TEAL,lw=1,ls='--',label='CV-selected threshold')
        axes[1].set_ylim(0,min(100,max(values.max()*1.3,selected_threshold*125,4)));axes[1].set_ylabel('Risk probability (%)');styled(axes[1],'b','Probability detail')
        date_axis(axes[1]);axes[1].set_xlabel('Forecast origin session');axes[0].set_xlabel('Forecast origin session')
        # Keep threshold lines and spikes from crossing the legend text.
        axes[1].legend(loc='upper left',frameon=True,facecolor='white',
                       edgecolor='none',framealpha=1,fontsize=8.5)
        alarms=int((risk[f'probability::{model}']>=selected_threshold).sum())
        recalled=int(((risk[f'probability::{model}']>=selected_threshold)&yes).sum())
        fixed_alarms=int((risk[f'probability::{model}']>=.5).sum())
        finish(fig,number,slug,model,
               f'{model}: three-seed mean probabilities of a next-observed-session unadjusted decline of at least 5%. Saved network settings, epochs and alarm threshold {selected_threshold:.6f} are reused from preceding training-only validation with fresh 14-input fitting. Panel (a) includes the fixed 0.5 reference; panel (b) shows probability detail and the {events} events among {len(risk)} holdout sessions. The saved threshold produces {alarms} alarms and detects {recalled} events; threshold 0.5 produces {fixed_alarms} alarms.',
               'Risk probabilities and detail views: '+('target-only training' if number==7 else 'panel pretraining and target fine-tuning'),'Risk analysis',number)
    for number,targets,height,slug in [(9,TARGETS[1:4],7.8,'a_share_forecasts'),(11,TARGETS[4:6],5.5,'overseas_forecasts'),(17,TARGETS[6:],5.8,'additional_instruments_forecasts')]:
        fig,axes=plt.subplots(len(targets),1,figsize=(7.1,height),layout='constrained')
        for i,(ax,target) in enumerate(zip(axes,targets)):price_panel(ax,target,chr(97+i),xlabel=i==len(targets)-1)
        axes[0].legend(loc='upper left',ncol=3,frameon=False,fontsize=8.8)
        finish(fig,number,slug,'Held-out price forecasts',
               'One-observed-session forecasts on each asset\'s final holdout, showing observed unadjusted closes, VCT predictions and the previous-close baseline. Asset-specific units and sample counts are indicated in each panel. Forecasts use actual previously observed histories and are not recursive multi-step forecasts.',
               'Test-set forecasts for other assets','Additional asset results' if number==17 else 'Cross-asset results',number if number<12 else None)
    fig,ax=plt.subplots(figsize=(7.1,3.8),layout='constrained')
    for target,color in zip(TARGETS[1:4],[BLUE,ORANGE,TEAL]):
        item=prepare(cfg['data'],target,cfg['start'],cfg['end'],'data/supplemental',90)
        use=item.dates>=pd.Timestamp('2022-05-01');p=item.price[use]
        ax.plot(item.dates[use],100*p/p[0],label=name(target),color=color,lw=1)
    styled(ax,title='Gold-stock unadjusted price indices');ax.set_ylabel('Price index (initial close = 100)');date_axis(ax)
    ax.legend(frameon=False,ncol=3,loc='upper left',fontsize=8.8)
    finish(fig,10,'normalized_prices','Gold-stock price indices',
           'Unadjusted price indices of the three A-share gold stocks from the first observed session on or after 1 May 2022 to 17 June 2026. Each series is normalized to 100 at its own first observed close. Corporate actions are not adjusted; the curves do not represent total-return investment performance.',
           'Normalized prices of three A-share gold stocks','Descriptive cross-asset analysis',10)

def summary_figures():
    rows=[]
    for target in TARGETS:
        t=METRICS[METRICS.target==target].set_index('model');v=t.loc['VCT'];r=t.loc['Ridge VAR'];p=t.loc['Previous close']
        rows.append([target,100*(v.price_rmse/p.price_rmse-1),100*(v.return_rmse/r.return_rmse-1),v.direction_accuracy_percent-r.direction_accuracy_percent])
    fig,axes=plt.subplots(3,1,figsize=(7.1,8.6),layout='constrained')
    for j,ax in enumerate(axes):
        v=np.array([x[j+1] for x in rows]);y=np.arange(len(TARGETS));good=v<0 if j<2 else v>0
        ax.axvline(0,color=GRAY,lw=.8);ax.scatter(v,y,c=np.where(good,BLUE,ORANGE),s=31,zorder=4)
        lim=max(abs(v).max(),.01);ax.set_xlim(-lim*1.5,lim*1.75)
        ax.set_yticks(y,[name(t) for t in TARGETS]);ax.invert_yaxis();ax.grid(axis='x',color='#e6eaed',lw=.6)
        styled(ax,chr(97+j),['Price RMSE relative to previous close','Log-change RMSE relative to Ridge VAR','Direction accuracy relative to Ridge VAR'][j])
        ax.set_xlabel('Relative difference (%)' if j<2 else 'Difference (percentage points)')
        for value,yy in zip(v,y):ax.annotate(f'{value:+.3f}',(value,yy),xytext=(7,0),textcoords='offset points',va='center',fontsize=8.5)
    finish(fig,13,'cross_asset_effects','Cross-asset VCT comparisons',
           'VCT point-estimate differences on each asset\'s common holdout: (a) price RMSE relative to the previous-close baseline; (b) log-change RMSE relative to Ridge VAR; (c) direction accuracy minus Ridge VAR in percentage points. Negative values favor VCT for RMSE and positive values favor VCT for direction accuracy. Blue denotes a favorable point estimate. Direction uncertainty is reported separately.',
           'VCT performance relative to baselines across eight assets','Main cross-asset results')
    models=[m for m in MAIN if m!='Previous close']
    fig,ax=plt.subplots(figsize=(7.1,5.6),layout='constrained')
    vals=np.array([[METRICS[(METRICS.target==t)&(METRICS.model==m)].iloc[0].return_rmse/
                    METRICS[(METRICS.target==t)&(METRICS.model=='Previous close')].iloc[0].return_rmse for m in models] for t in TARGETS])
    from matplotlib.colors import TwoSlopeNorm
    span=max(abs(vals-1).max(),.005)
    im=ax.imshow(vals,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=1-span,vcenter=1,vmax=1+span))
    ax.set_xticks(range(len(models)),[SHORT.get(m,m) for m in models],rotation=45,ha='right',rotation_mode='anchor')
    ax.set_yticks(range(len(TARGETS)),[name(t) for t in TARGETS]);ax.tick_params(length=0);ax.spines[:].set_visible(False)
    for i in range(len(TARGETS)):
        for j in range(len(models)):
            ax.text(j,i,f'{vals[i,j]:.3f}',ha='center',va='center',fontsize=8.5,color='white' if abs(vals[i,j]-1)>span*.65 else INK)
    bar=fig.colorbar(im,ax=ax,shrink=.7,pad=.025);bar.set_label('RMSE / previous-close RMSE',fontsize=9)
    ax.set_title('Log-change forecasting  |  common-holdout RMSE ratios',loc='left',weight='bold',fontsize=11,pad=12)
    finish(fig,14,'model_rmse_ratios','Model comparison across eight assets',
           'Holdout log-change RMSE divided by the zero-log-change (previous-close) baseline RMSE for eight assets. Values below 1 indicate lower error than the baseline. All principal forecasting models are shown; module ablations are reported separately. Ratios compare models within an asset and do not pool errors across currencies.',
           'Main-model return RMSE comparison across eight assets','Main model comparison')
    fig,axes=plt.subplots(3,1,figsize=(7.1,8.2),layout='constrained')
    for j,ab in enumerate(ABLATION[1:]):
        vals=[]
        for t in TARGETS:
            table=METRICS[METRICS.target==t].set_index('model');vals.append(100*(table.loc[ab].return_rmse/table.loc['VCT'].return_rmse-1))
        y=np.arange(len(TARGETS));ax=axes[j];ax.axvline(0,color=GRAY,lw=.8)
        ax.scatter(vals,y,color=[BLUE if v>0 else ORANGE for v in vals],s=30,zorder=4)
        lim=max(max(abs(np.array(vals))),.01);ax.set_xlim(-lim*1.4,lim*1.7)
        ax.set_yticks(y,[name(t) for t in TARGETS]);ax.invert_yaxis()
        styled(ax,chr(97+j),SHORT.get(ab,ab));ax.set_xlabel('Ablation RMSE relative to full VCT (%)')
        for v,yy in zip(vals,y):ax.annotate(f'{v:+.3f}',(v,yy),xytext=(7,0),textcoords='offset points',va='center',fontsize=8.5)
    finish(fig,15,'ablation_effects','Saved-configuration module ablations',
           'Relative change in holdout log-change RMSE when removing (a) VAR, (b) CNN, and (c) iTransformer attention from VCT. Positive values indicate higher error after removal. Each removed-component family is refitted using its previously selected configuration. Without VAR is identical to the standalone CNN-iTransformer. Separately reported controlled removals preserve the selected VCT settings and epoch count. Effects vary by asset; these point estimates alone do not establish a statistically significant contribution.',
           'Module ablations: return RMSE changes across eight assets','Ablation analysis')
    fig,axes=plt.subplots(1,3,figsize=(7.1,5.5),layout='constrained',sharey=True)
    for ax,model,letter,color in zip(axes,['VCT','Ridge VAR','CNN-iTransformer'],'abc',[BLUE,ORANGE,TEAL]):
        df=BLOCK[BLOCK.model==model].set_index('target').loc[TARGETS];v=df.direction_percent.to_numpy();lo=df.moving_block_low_percent.to_numpy();hi=df.moving_block_high_percent.to_numpy()
        ax.errorbar(v,np.arange(len(TARGETS)),xerr=[v-lo,hi-v],fmt='o',ms=4,lw=.9,capsize=2,color=color)
        ax.axvline(50,color=GRAY,ls='--',lw=.7);ax.set_xlim(25,80);ax.set_xticks([30,50,70]);ax.set_yticks(range(len(TARGETS)),[name(t) for t in TARGETS]);ax.invert_yaxis()
        styled(ax,letter,SHORT.get(model,model));ax.set_xlabel('Direction accuracy (%)')
    finish(fig,18,'direction_uncertainty','Direction accuracy with block intervals',
           'Holdout direction accuracy with pointwise 95% circular moving-block bootstrap intervals for VCT, Ridge VAR and CNN-iTransformer. Blocks contain ceil(n^(1/3)) consecutive observed sessions, wrapping at the end; 2,000 replicates and seed 42 are used. Exact zero is a separate sign category. The intervals are descriptive and are not simultaneous confidence intervals or paired model-difference tests. The 50% line is a visual reference.',
           'Direction accuracy with intervals accounting for serial dependence','Direction evaluation')


def validation_figures():
    from gold_forecasting.data import chronological_split
    data=prepare('data/raw/stock_prices.xlsx','600547.SS','2016-06-17','2026-06-17','data/supplemental')
    split,folds=chronological_split(len(data.dates),.75,96,4)
    history=pd.read_csv(ROOT/'600547.SS/vct_revalidation_history.csv')
    fig,axes=plt.subplots(2,1,figsize=(7.1,6.4),layout='constrained')
    for fold,frame in history.groupby('fold'):
        axes[0].plot(frame.epoch,np.sqrt(frame.validation_return_mse),marker='o',ms=4,label=f'Fold {fold}')
    styled(axes[0],'a','Fixed saved VCT configuration | 14 input series')
    axes[0].set(xlabel='Training epoch',ylabel='Validation return RMSE')
    axes[0].set_xticks(sorted(history.epoch.unique()));axes[0].legend(frameon=False,ncol=4,fontsize=8)
    last=history.groupby('fold').tail(1)
    axes[1].bar(last.fold,np.sqrt(last.validation_return_mse),color=BLUE,width=.6)
    styled(axes[1],'b','Recalculated forward validation at the saved epoch')
    axes[1].set(xlabel='Expanding fold',ylabel='Validation return RMSE',xticks=range(1,5))
    finish(fig,19,'shandong_forward_cv_search','Forward validation of the saved VCT configuration',
           'Recalculated training-only four-fold forward validation using 14 input series and the saved VCT configuration. Forecasts average seeds 42, 43 and 44. The saved configuration and epoch are held fixed; these curves do not select a new optimum or use final holdout scores.',
           'Four-fold forward validation of the saved VCT configuration','Methods')
    fig,ax=plt.subplots(figsize=(7.1,4.5),layout='constrained')
    for k,(a,b) in enumerate(folds):
        ax.barh(k,a,color=BLUE,height=.5);ax.barh(k,b-a,left=a,color=TEAL,height=.5)
    ax.barh(4,split,color=BLUE,height=.5);ax.barh(4,len(data.dates)-split,left=split,color=ORANGE,height=.5)
    ax.set(xlim=(0,len(data.dates)),ylim=(-.7,4.7),xlabel='Aligned usable return row',yticks=range(5),
           yticklabels=['CV fold 1','CV fold 2','CV fold 3','CV fold 4','Final fit and test'])
    ax.invert_yaxis();styled(ax,title='75:25 chronological protocol | 96-session histories')
    ax.legend(handles=[Patch(fc=BLUE,label='Training prefix'),Patch(fc=TEAL,label='Validation'),Patch(fc=ORANGE,label='Final 25% test')],
              loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3,frameon=False)
    finish(fig,20,'forward_validation_protocol','Chronological split and forward validation',
           'Eight assets use floor(0.75 times usable return rows) for training and the remainder for testing. Four expanding validation folds lie wholly inside training. Shandong Gold has 1797 training records, 1701 training windows after the 96-row context, and 599 test records. Saved parameters are reused for the reduced-schema refit.',
           '75:25 split and forward validation','Methods')


def main():
    FIG.mkdir(parents=True,exist_ok=True);TABLE.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.labelsize':9.5,'xtick.labelsize':8.5,'ytick.labelsize':9,
                         'legend.fontsize':9,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.pad_inches':.05})
    assert len(METRICS)==128 and set(METRICS.target)==set(TARGETS)
    base_figures();summary_figures();validation_figures()
    (OUT/'contents.json').write_text(json.dumps(dict(figures=ITEMS),ensure_ascii=False,indent=2)+'\n')
    print(f'Generated {len(ITEMS)} retained figures.',flush=True)


if __name__=='__main__':main()

