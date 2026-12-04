"""Explicitly regenerate and freeze exchange schedules outside any training run."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
import exchange_calendars as xc
from gold_forecasting.data import sha256,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir',default='data/calendars');p.add_argument('--start',default='2016-06-01')
    p.add_argument('--end',default='2026-07-10');p.add_argument('--overwrite',action='store_true')
    a=p.parse_args();out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists() and not a.overwrite: raise ValueError('Frozen calendars exist; choose another directory or explicitly --overwrite and retrain.')
    manifest=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),package='exchange_calendars',
                  version=xc.__version__,start=a.start,end=a.end,schedules={},
                  sources=['https://github.com/gerrymanoim/exchange_calendars',
                           'https://www.hkex.com.hk/News/Market-Communications/2020/2010132news?sc_lang=en',
                           'https://www.hkex.com.hk/News/Market-Communications/2023/2307172news?sc_lang=en',
                           'https://www.hkex.com.hk/News/Market-Communications/2016/160725news?sc_lang=en',
                           'https://www.hkex.com.hk/Global/Exchange/FAQ/Securities-Market/Trading/CAS?sc_lang=en'],
                  limitations=['Rule-based exchange schedules are not security-specific suspension records.',
                               'HK 10-minute conservative auction buffer from 2016-07-25; HSI uses same upper bound.',
                               'Daily source vendor publication timestamps/revision vintages are unavailable; closing or next-UTC-midnight availability is an operational assumption.'])
    exceptions=Path(__file__).resolve().parents[1]/'data/calendars/hk_weather_overrides.csv'
    weather=pd.read_csv(exceptions)
    manifest['weather_overrides']=dict(file='hk_weather_overrides.csv',sha256=sha256(exceptions),
                                      records=weather.fillna('').to_dict('records'))
    manifest['sources']+=weather.source_url.tolist()
    if exceptions.resolve()!=(out/'hk_weather_overrides.csv').resolve():
        (out/'hk_weather_overrides.csv').write_bytes(exceptions.read_bytes())
    for name in ['XSHG','XHKG','XNYS']:
        c=xc.get_calendar(name,start=a.start,end=a.end);s=c.schedule[['open','close']].copy();s.index.name='date'
        s['early_close']=s.index.isin(c.early_closes)
        if name=='XHKG':
            for item in weather.to_dict('records'):
                day=pd.Timestamp(item['date'])
                if item['action']=='closed': s=s.drop(index=day,errors='ignore')
                elif day in s.index:
                    s.loc[day,'close']=pd.Timestamp(f"{item['date']} {item['close_local']}",tz='Asia/Hong_Kong').tz_convert('UTC')
                    s.loc[day,'early_close']=True
        s['available_utc']=s['close']
        if name=='XHKG': s.loc[s.index>=pd.Timestamp('2016-07-25'),'available_utc']+=pd.Timedelta(minutes=10)
        file=out/f'{name}.csv';s.to_csv(file)
        manifest['schedules'][name]=dict(file=file.name,sha256=sha256(file),rows=len(s),early_close_count=int(s.early_close.sum()))
    write_json(out/'manifest.json',manifest)


if __name__=='__main__': main()
