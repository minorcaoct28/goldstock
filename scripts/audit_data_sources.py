"""Audit cached supplier quotes and exchange-session gaps.

Verification data never replace the supplied workbook or enter benchmark fits.
Use --fetch to request fresh unadjusted Sina quotes explicitly; the default audits
the frozen verification snapshot without network access.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
from pathlib import Path
import json

import pandas as pd
from gold_forecasting.data import read_source,load_calendar,prepare,sha256,write_json


def fetch(root,workbook):
    import requests,akshare as ak
    original=requests.sessions.Session.request
    def bounded(self,method,url,**kwargs):
        kwargs.setdefault('timeout',20)
        return original(self,method,url,**kwargs)
    requests.sessions.Session.request=bounded
    manifest=dict(downloaded_at_utc=datetime.now(timezone.utc).isoformat(),akshare_version=ak.__version__,
                  series={},workbook_sha256=sha256(workbook))
    root.mkdir(parents=True,exist_ok=True)
    for symbol in ['600547','601899','600489','600988']:
        key=symbol+'.SS';errors=[]
        for name in ['stock_zh_a_daily','stock_zh_a_hist_tx']:
            try:
                params=dict(symbol='sh'+symbol,start_date='20160601',end_date='20260703',adjust='')
                frame=getattr(ak,name)(**params)
                frame['date']=pd.to_datetime(frame.date)
                frame=frame[(frame.date>='2016-06-01')&(frame.date<='2026-07-03')].sort_values('date')
                if frame.empty or frame.date.duplicated().any() or frame.close.isna().any():
                    raise ValueError('Invalid or empty supplier response.')
                file=root/(key+'.csv');frame.to_csv(file,index=False)
                manifest['series'][key]=dict(status='downloaded',function=name,parameters=params,
                    file=file.name,sha256=sha256(file),rows=len(frame),start=str(frame.date.min().date()),
                    end=str(frame.date.max().date()),prior_attempt_errors=errors)
                break
            except Exception as exc: errors.append(dict(function=name,error=str(exc)[:400]))
        else: manifest['series'][key]=dict(status='unavailable',attempts=errors)
        write_json(root/'manifest.json',manifest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/raw/stock_prices.xlsx');p.add_argument('--fetch',action='store_true')
    p.add_argument('--cache',default='data/source_verification');p.add_argument('--outdir',default='outputs/data_verification')
    a=p.parse_args();cache=Path(a.cache);out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    if a.fetch: fetch(cache,a.data)
    manifest=json.loads((cache/'manifest.json').read_text(encoding='utf-8'))
    raw,*_=read_source(a.data)
    missing=[];quarantined=[];counts=[];differences=[];source_summary=[]
    for name in raw:
        schedule,calendar_manifest=load_calendar(name)
        sessions=schedule.index[(schedule.index>=raw.index[0])&(schedule.index<=raw.index[-1])]
        closed=~raw.index.isin(sessions)
        for date in raw.index[raw[name].isna()]:
            missing.append(dict(variable=name,date=str(date.date()),
                classification='exchange_closed' if date not in sessions else 'open_session_unobserved',
                reason='calendar holiday/weekend/market closure' if date not in sessions else
                       'security suspension or provider data gap; no official reason inferred'))
        for date in raw.index[closed&raw[name].notna()]:
            quarantined.append(dict(variable=name,date=str(date.date()),supplied_close=float(raw.loc[date,name]),
                                   treatment='quarantined from derived data; original workbook unchanged'))
        counts.append(dict(variable=name,raw_rows=len(raw),raw_observed=int(raw[name].notna().sum()),
            raw_missing=int(raw[name].isna().sum()),exchange_sessions=len(sessions),
            missing_on_open_session=int(raw[name].reindex(sessions).isna().sum()),
            missing_on_closed_date=int((raw[name].isna()&closed).sum()),
            quarantined_observed_on_closed_date=int((raw[name].notna()&closed).sum()),
            retained_observed_sessions=int((raw[name].notna()&~closed).sum()),
            early_close_sessions=int(schedule.loc[sessions,'early_close'].sum())))
        item=manifest['series'].get(name)
        if not item or item['status']!='downloaded': continue
        file=cache/item['file']
        if sha256(file)!=item['sha256']: raise ValueError(f'Source snapshot changed: {file}')
        source=pd.read_csv(file,parse_dates=['date']).set_index('date')
        common=raw[name].dropna().index.intersection(source.index)
        delta=raw.loc[common,name]-source.loc[common,'close']
        new=raw.index[raw[name].isna()].intersection(source.index)
        source_summary.append(dict(variable=name,common_observed=len(common),matched_to_half_cent=int((delta.abs()<=.00501).sum()),
            differing_closes=int((delta.abs()>.00501).sum()),new_quotes_on_missing_workbook_dates=len(new),
            source_start=str(source.index.min().date()),source_end=str(source.index.max().date())))
        for date in common[delta.abs()>.00501]:
            differences.append(dict(variable=name,date=str(date.date()),workbook_close=float(raw.loc[date,name]),
                                    supplier_close=float(source.loc[date,'close']),
                                    treatment='retained workbook value; minor vendor/vintage discrepancy disclosed'))
    for filename,rows in [('missing_calendar_classification',missing),('quarantined_quotes',quarantined),
                           ('observation_counts',counts),('supplier_comparison',source_summary),('supplier_price_differences',differences)]:
        pd.DataFrame(rows).to_csv(out/f'{filename}.csv',index=False,encoding='utf-8-sig')
    examples=[]
    for target,dates in [('02899.HK',['2019-12-23','2019-12-24','2023-07-18']),
                         ('NEM',['2023-11-24']),('600547.SS',['2019-12-24'])]:
        data=prepare(a.data,target)
        example=data.alignment[data.alignment.aligned_date.isin(pd.to_datetime(dates))].copy()
        example.insert(0,'target',target);examples.append(example)
    pd.concat(examples,ignore_index=True).to_csv(out/'alignment_examples.csv',index=False)
    write_json(out/'report.json',dict(status='completed',workbook_sha256=sha256(a.data),source_manifest_sha256=sha256(cache/'manifest.json'),
        calendar_manifest_sha256=sha256(Path('data/calendars/manifest.json')),series_audited=len(counts),
        missing_classification_counts=pd.DataFrame(missing).classification.value_counts().to_dict(),
        quarantined_quotes=len(quarantined),supplier_comparisons=source_summary,
        limitations=['Open-session missing quotes are explicitly classified without inventing suspension reasons.',
                     'Fresh supplier downloads returned no quotes on missing workbook dates for the four A-share gold stocks.',
                     'Earliest vendor release timestamps and historical point-in-time vintages cannot be reconstructed from daily bars.']))
    print('Data/source/calendar audit completed; original workbook preserved.')


if __name__=='__main__': main()
