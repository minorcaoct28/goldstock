"""Fetch exact supplemental series; never replace XAUUSD with futures or USD/CNY with DXY."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from gold_forecasting.data import sha256, write_json


def download(name, start, end):
    import akshare as ak
    if name == 'XAUUSD':
        # AKShare explicitly identifies XAU as London spot gold; GC is COMEX futures.
        # Never substitute GC or GLD for this variable.
        try:
            df = ak.futures_foreign_hist(symbol='XAU')
            if not {'date','close'}.issubset(df) or len(df)<100:
                raise ValueError('Sina XAU history is incomplete')
            source,identifier = 'AKShare / Sina','hf_XAU (London spot gold, not GC futures)'
            url = 'https://finance.sina.com.cn/futures/quotes/XAU.shtml'
        except Exception:
            url = 'https://stooq.com/q/d/l/'
            r = requests.get(url, params={'s':'xauusd','i':'d', 'd1':start.replace('-',''),
                                         'd2':end.replace('-','')}, timeout=30)
            r.raise_for_status()
            df = pd.read_csv(StringIO(r.text)).rename(columns={'Date':'date','Close':'close'})
            source,identifier = 'Stooq','XAUUSD spot gold in USD/troy ounce'
        unit = 'USD/troy ounce'
        rule = 'date-only daily bar; conservative availability at following UTC midnight; actual bar cutoff unverified'
        close_time, next_day = '00:00', True
    elif name == 'DXY':
        try:
            # Preserve provider-defined identifiers and expose English column names.
            df = ak.index_global_hist_em(symbol='\u7f8e\u5143\u6307\u6570').rename(
                columns={'\u65e5\u671f':'date','\u6700\u65b0\u4ef7':'close'})
            source,identifier,url = 'AKShare / Eastmoney','100.UDI (US Dollar Index)','https://quote.eastmoney.com/gb/zsUDI.html'
        except Exception:
            df = yahoo_daily('DX-Y.NYB',start,end)
            source,identifier,url = 'Yahoo Finance','DX-Y.NYB (US Dollar Index)','https://finance.yahoo.com/quote/DX-Y.NYB/history/'
        unit = 'index points'
        rule = 'date-only global daily bar; conservative availability at following UTC midnight; actual bar cutoff unverified'
        close_time, next_day = '00:00', True
    elif name == 'USDCNY':
        try:
            df = ak.forex_hist_em(symbol='USDCNYC').rename(
                columns={'\u65e5\u671f':'date','\u6700\u65b0\u4ef7':'close'})
            source,identifier,url = 'AKShare / Eastmoney','120.USDCNYC (onshore USD/CNY)','https://quote.eastmoney.com/cnyrate/USDCNYC.html'
        except Exception:
            df = yahoo_daily('CNY=X',start,end)
            source,identifier,url = 'Yahoo Finance','CNY=X (USD/CNY quote)','https://finance.yahoo.com/quote/CNY=X/history/'
        unit = 'CNY per USD'
        rule = 'date-only daily quote; conservative availability at following UTC midnight; actual bar cutoff unverified'
        close_time, next_day = '00:00', True
    else:
        raise ValueError(name)
    df = df[['date','close']].copy()
    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    df['close'] = pd.to_numeric(df['close'], errors='raise')
    df = df[(df.date >= start) & (df.date <= end)].sort_values('date')
    if len(df) < 100 or df.date.duplicated().any() or df.close.isna().any() or (df.close <= 0).any():
        raise ValueError(f'{name}: empty, short or invalid response; not accepted as a complete dataset.')
    if (pd.Timestamp(df.date.iloc[0])-pd.Timestamp(start)).days>14 or (pd.Timestamp(end)-pd.Timestamp(df.date.iloc[-1])).days>7:
        raise ValueError(f'{name}: response does not cover requested endpoints: {df.date.iloc[0]}..{df.date.iloc[-1]}')
    info = dict(name=name, source=source, series_id=identifier, url=url, timezone='UTC',
                close_time=close_time, next_day=next_day, unit=unit, price_type='daily close/last quote',
                availability_rule=rule, rows=len(df), start=df.date.iloc[0], end=df.date.iloc[-1])
    return df, info


def yahoo_daily(symbol,start,end):
    from curl_cffi import requests as browser_requests
    # Explicit dates and raw close, never adjusted close or a futures proxy.
    r = browser_requests.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}',
        params=dict(period1=int(pd.Timestamp(start,tz='UTC').timestamp()),
                    period2=int((pd.Timestamp(end,tz='UTC')+pd.Timedelta(days=1)).timestamp()),
                    interval='1d'),timeout=30,impersonate='chrome')
    r.raise_for_status()
    result = r.json()['chart']['result'][0]
    dates = pd.to_datetime(result['timestamp'],unit='s',utc=True).tz_convert(result['meta']['exchangeTimezoneName']).date
    df = pd.DataFrame({'date':dates,'close':result['indicators']['quote'][0]['close']})
    return df.dropna(subset=['close'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', default='2016-06-01')
    p.add_argument('--end', default='2026-06-17')
    p.add_argument('--outdir', default='data/supplemental')
    p.add_argument('--series', nargs='+', default=['XAUUSD','DXY','USDCNY'], choices=['XAUUSD','DXY','USDCNY'])
    a = p.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    # Bound every AKShare HTTP call, including requests that omit a timeout.
    original = requests.sessions.Session.request
    def bounded(self, method, url, **kwargs):
        kwargs.setdefault('timeout', 30)
        return original(self, method, url, **kwargs)
    requests.sessions.Session.request = bounded
    manifest_path = out/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {'series':{}}
    manifest.update(downloaded_at_utc=datetime.now(timezone.utc).isoformat(),requested_start=a.start,requested_end=a.end)
    # Import once before threads: AKShare initialization is not thread-safe.
    import akshare  # noqa: F401
    def fetch(name):
        try:
            df, info = download(name, a.start, a.end)
            filename = f'{name}.csv'
            df.to_csv(out/filename, index=False)
            info.update(status='downloaded', file=filename, sha256=sha256(out/filename))
            return name, info
        except Exception as exc:
            return name, dict(status='failed', error=f'{type(exc).__name__}: {exc}')
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, info in pool.map(fetch, a.series):
            manifest['series'][name] = info
            print(name, info['status'], info.get('rows', info.get('error')), flush=True)
    write_json(out/'manifest.json', manifest)
    if any(x['status'] != 'downloaded' for x in manifest['series'].values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
