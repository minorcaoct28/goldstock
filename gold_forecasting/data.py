"""Read-only source loading, availability-aware alignment, and reproducible audits."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ASSETS = {
    '600547.SS': ('Shandong Gold', 'Asia/Shanghai', '15:00', 'CNY'),
    '601899.SS': ('Zijin Mining A', 'Asia/Shanghai', '15:00', 'CNY'),
    '600489.SS': ('Zhongjin Gold', 'Asia/Shanghai', '15:00', 'CNY'),
    '600988.SS': ('Chifeng Gold', 'Asia/Shanghai', '15:00', 'CNY'),
    'NEM': ('Newmont', 'America/New_York', '16:00', 'USD'),
    '02899.HK': ('Zijin Mining H', 'Asia/Hong_Kong', '16:10', 'HKD'),
    '000300.SS': ('CSI 300', 'Asia/Shanghai', '15:00', 'index points'),
    '^HSI': ('Hang Seng', 'Asia/Hong_Kong', '16:10', 'index points'),
    '^IXIC': ('Nasdaq Composite', 'America/New_York', '16:00', 'index points'),
    '510300.SS': ('CSI 300 ETF', 'Asia/Shanghai', '15:00', 'CNY'),
    '601857.SS': ('PetroChina', 'Asia/Shanghai', '15:00', 'CNY'),
}
MARKET_INDEX = {'NEM': '^IXIC', '02899.HK': '^HSI'}
CALENDAR_DIR = Path(__file__).resolve().parents[1]/'data/calendars'


def exchange_for(asset):
    return 'XHKG' if asset in {'02899.HK','^HSI'} else 'XNYS' if asset in {'NEM','^IXIC'} else 'XSHG'


def load_calendar(asset, calendar_dir=CALENDAR_DIR):
    """Read a frozen, checksummed schedule; never download or infer holidays at training time."""
    root = Path(calendar_dir)
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    item = manifest['schedules'][exchange_for(asset)]
    file = root/item['file']
    if sha256(file)!=item['sha256']:
        raise ValueError(f'Exchange calendar checksum mismatch: {file}')
    frame = pd.read_csv(file)
    frame['date'] = pd.to_datetime(frame['date'])
    for name in ['open','close','available_utc']:
        frame[name] = pd.to_datetime(frame[name],utc=True)
    return frame.set_index('date'),manifest


def market_availability(dates, asset, calendar_dir=CALENDAR_DIR):
    if calendar_dir is None:
        _,tz,close,_ = ASSETS[asset]
        return availability(dates,tz,close)
    schedule,manifest = load_calendar(asset,calendar_dir)
    dates = pd.DatetimeIndex(dates)
    if not dates.isin(schedule.index).all():
        raise ValueError('Non-session date passed to market availability; quarantine source records first.')
    return pd.DatetimeIndex(schedule.loc[dates,'available_utc'])


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local_dates(values):
    # ISO midnight-Z cells are session DATE labels, not observed release timestamps.
    return pd.to_datetime(values, utc=True, errors='raise').dt.tz_convert(None).dt.normalize()


def availability(dates, timezone, close_time, conservative_next_day=False):
    h, m = map(int, close_time.split(':'))
    local = pd.DatetimeIndex(dates) + pd.Timedelta(hours=h, minutes=m)
    if conservative_next_day:
        local += pd.Timedelta(days=1)
    return local.tz_localize(timezone, ambiguous='raise', nonexistent='raise').tz_convert('UTC')


def read_source(path, start=None, end=None, supplemental=None):
    path = Path(path)
    frame = pd.read_excel(path) if path.suffix.lower() in {'.xlsx', '.xls'} else pd.read_csv(path)
    frame = frame.rename(columns={'Date': 'date'})
    if 'date' not in frame:
        raise ValueError('Input must contain Date or date and named price columns.')
    frame['date'] = local_dates(frame['date'])
    if frame['date'].duplicated().any():
        raise ValueError('Duplicate session dates; resolve them explicitly rather than silently averaging.')
    frame = frame.sort_values('date').set_index('date')
    if start:
        frame = frame.loc[pd.Timestamp(start):]
    if end:
        frame = frame.loc[:pd.Timestamp(end)]
    if frame.empty:
        raise ValueError('Empty requested date range.')
    for c in frame:
        if c not in ASSETS:
            raise ValueError(f'Unknown column {c!r}; add its identifier and availability rule first.')
        frame[c] = pd.to_numeric(frame[c], errors='raise')
        observed = frame[c].dropna()
        if not np.isfinite(observed).all() or (observed <= 0).any():
            raise ValueError(f'{c}: non-finite/non-positive prices cannot be log-transformed.')
    meta = {c: dict(zip(('name', 'timezone', 'close_time', 'unit'), ASSETS[c]),
                    source='AKShare (user supplied)', series_id=c, price_type='unadjusted close',
                    availability_rule='nominal regular-session close; HK uses conservative 16:10',
                    next_day=False) for c in frame}
    supplemental_series = {}
    manifest = None
    if supplemental:
        manifest_path = Path(supplemental) / 'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            for c, item in manifest.get('series', {}).items():
                if item.get('status') != 'downloaded':
                    continue
                file = Path(supplemental) / item['file']
                if sha256(file) != item['sha256']:
                    raise ValueError(f'Supplemental source checksum mismatch: {file}')
                s = pd.read_csv(file)
                s['date'] = local_dates(s['date'])
                if s['date'].duplicated().any():
                    raise ValueError(f'{c}: duplicated supplemental dates.')
                s['close'] = pd.to_numeric(s['close'], errors='raise')
                if not np.isfinite(s['close']).all() or (s['close'] <= 0).any():
                    raise ValueError(f'{c}: invalid supplemental price.')
                # Keep pre-start history for the first availability-aware lookup.
                supplemental_series[c] = s.set_index('date')['close'].sort_index().loc[:frame.index[-1]]
                meta[c] = item
    return frame, meta, supplemental_series, manifest


@dataclass
class Dataset:
    dates: pd.DatetimeIndex
    price: np.ndarray
    returns: np.ndarray
    X: np.ndarray
    features: list[str]
    target_index: int
    audit: dict
    alignment: pd.DataFrame
    dictionary: pd.DataFrame


def prepare(path, target='600547.SS', start=None, end=None, supplemental='data/supplemental',
            max_staleness_days=90, calendar_dir=CALENDAR_DIR):
    frame, meta, extra, manifest = read_source(path, start, end, supplemental)
    if target not in frame or target not in ASSETS:
        raise ValueError(f'Target {target!r} absent or has no market availability definition.')
    raw = frame.copy()
    quarantined,missing = [],[]
    calendar_manifest = None
    for c in frame:
        if calendar_dir is None:
            sessions = frame.index
        else:
            schedule,calendar_manifest = load_calendar(c,calendar_dir)
            if frame.index[0]<pd.Timestamp(calendar_manifest['start']) or frame.index[-1]>pd.Timestamp(calendar_manifest['end']):
                raise ValueError('Requested data outside the frozen exchange calendar; regenerate and freeze it explicitly.')
            sessions = schedule.index
        closed = ~frame.index.isin(sessions)
        for d in frame.index[closed & frame[c].notna()]:
            quarantined.append(dict(date=str(d.date()),variable=c,value=float(frame.loc[d,c]),
                                    reason='exchange closed; supplied quote is not an observed-session trade',
                                    treatment='excluded from derived features and target; workbook preserved'))
        frame.loc[closed,c] = np.nan
        for d in raw.index[raw[c].isna()]:
            missing.append(dict(date=str(d.date()),variable=c,
                                classification='exchange_closed' if d not in sessions else 'open_session_unobserved',
                                treatment='no target filling; covariates use last available observed quote'))
    dates = frame.index[frame[target].notna()]
    tmeta = meta[target]
    origins = market_availability(dates,target,calendar_dir)
    left = pd.DataFrame({'aligned_date': dates, 'origin_utc': origins})
    levels, diagnostics, dictionary = [], [], []
    series = {c: frame[c].dropna() for c in frame}
    series.update(extra)
    for c, s in series.items():
        m = meta[c]
        releases = (market_availability(s.index,c,calendar_dir) if c in ASSETS else
                    availability(s.index,m['timezone'],m['close_time'],m.get('next_day',False)))
        right = pd.DataFrame({'release_utc': releases, 'source_date': s.index, 'value': s.to_numpy()})
        aligned = pd.merge_asof(left, right.sort_values('release_utc'), left_on='origin_utc',
                                right_on='release_utc', direction='backward', allow_exact_matches=True)
        age = (aligned['origin_utc'] - aligned['release_utc']).dt.total_seconds() / 86400
        value = aligned['value'].where(age <= max_staleness_days)
        levels.append(value.to_numpy())
        diagnostics.append(pd.DataFrame({
            'aligned_date': dates, 'variable': c, 'origin_utc': origins,
            'source_date': aligned['source_date'], 'source_available_utc': aligned['release_utc'],
            'age_days': age, 'price_asof': value,
            'carried_from_earlier_session': aligned['source_date'].to_numpy() < dates.to_numpy(),
        }))
        dictionary.append(dict(feature=f'log_return::{c}', source_column=c, name=m['name'],
                               series_id=m['series_id'], unit=m['unit'], source=m['source'],
                               timezone=m['timezone'], nominal_close=m['close_time'],
                               availability_rule=('frozen exchange session close, including early closes; '
                                                  'HK adds 10-minute auction upper bound from 2016-07-25; '
                                                  'vendor latency unverified' if c in ASSETS and calendar_dir is not None
                                                  else m['availability_rule']),
                               transformation='diff(log(as-of close)) on target observed-session calendar',
                               price_type=m.get('price_type', 'close'),
                               forecast_lag='window excludes target t; latest feature row t-1'))
    prices = np.column_stack(levels)
    X = np.full_like(prices, np.nan)
    X[1:] = np.diff(np.log(prices), axis=0)
    target_price = frame.loc[dates, target].to_numpy(float)
    y = np.full(len(dates), np.nan)
    y[1:] = np.diff(np.log(target_price))
    # Preserve chronology: discard only the leading warm-up. Internal failures are explicit.
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
    if not valid.any():
        raise ValueError('No complete aligned return rows.')
    first = int(np.flatnonzero(valid)[0])
    if not valid[first:].all():
        bad = dates[first:][~valid[first:]].strftime('%Y-%m-%d').tolist()
        raise ValueError(f'No causal observation within {max_staleness_days} days at {bad[:12]}; '
                         'fetch the missing source or explicitly change staleness policy. No interpolation performed.')
    jumps = []
    for c, s in series.items():
        change = s.pct_change(fill_method=None)
        for d in change.index[change.abs() > .25]:
            jumps.append(dict(date=str(d.date()), variable=c, simple_change=float(change.loc[d]),
                              treatment='retained; unadjusted close may contain corporate actions; verify source'))
    audit = dict(source=str(Path(path).resolve()), source_sha256=sha256(path), target=target,
                 source_date_start=str(frame.index[0].date()), source_date_end=str(frame.index[-1].date()),
                 raw_calendar_rows=len(frame), observed_target_closes=len(dates),
                 initial_return_warmup_removed=first, usable_return_rows=len(dates)-first,
                 raw_missing_counts={c: int(raw[c].isna().sum()) for c in frame},
                 raw_missing_observations=missing, large_price_changes=jumps,
                 quarantined_non_session_quotes=quarantined,calendar_manifest=calendar_manifest,
                 max_staleness_days=max_staleness_days, supplemental_manifest=manifest,
                 feature_count=len(series), feature_identifiers=list(series),
                 missing_policy='No target filling, backfill, interpolation, or global-median imputation. '
                                'Covariates use last available observed close only, with recorded age, '
                                'including known older quotes during suspensions; these are not new trades.',
                 forecast_origin='previous observed target-market session close (frozen schedule/auction upper bound)',
                 forecast_horizon='one observed target-market session, not necessarily one exchange trading day',
                 limitations=['Provider timestamps/revision vintages and security-specific suspension reasons absent.',
                              'Exchange-close availability is an operational assumption, not a verified vendor publication timestamp.',
                              'Unadjusted closes can jump on corporate actions; price changes are not total investment returns.',
                              'Historical holdout has been discussed previously; cannot claim it was never viewed.'])
    names = list(series)
    alignment = pd.concat(diagnostics, ignore_index=True)
    audit['covariate_quotes_older_than_14_days'] = {
        c:int(((alignment.variable==c)&(alignment.age_days>14)).sum()) for c in names}
    return Dataset(dates[first:], target_price[first:], y[first:], X[first:].astype('float32'),
                   names, names.index(target), audit, alignment,
                   pd.DataFrame(dictionary))


def export_audit(data, outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/'data_audit.json', data.audit)
    pd.DataFrame(data.audit['raw_missing_observations'], columns=['date','variable','classification','treatment']).to_csv(
        out/'missing_observations.csv', index=False)
    pd.DataFrame(data.audit['quarantined_non_session_quotes'],columns=['date','variable','value','reason','treatment']).to_csv(
        out/'quarantined_non_session_quotes.csv',index=False)
    pd.DataFrame(data.audit['large_price_changes'], columns=['date','variable','simple_change','treatment']).to_csv(
        out/'large_price_changes.csv', index=False)
    data.dictionary.to_csv(out/'feature_dictionary.csv', index=False)
    data.alignment.to_csv(out/'alignment_audit.csv', index=False)
    pd.DataFrame(data.X, index=data.dates, columns=data.features).rename_axis('date').to_csv(out/'aligned_returns.csv')


def chronological_split(n, fraction=.9, lookback=96, folds=4):
    if not 0.5 <= fraction < 1 or folds < 1 or lookback < 2:
        raise ValueError('Require 0.5 <= training fraction < 1, folds >= 1, lookback >= 2.')
    split = int(n*fraction)
    bounds = np.linspace(int(split*.5), split, folds+1, dtype=int)
    if bounds[0] <= lookback+32 or np.min(np.diff(bounds)) < 10 or n-split < 10:
        raise ValueError('Insufficient observations for requested lookback, validation folds and final test.')
    return split, [(int(a),int(b)) for a,b in zip(bounds[:-1],bounds[1:])]


def core_var_indices(data, require_macro=False):
    target = data.features[data.target_index]
    index = MARKET_INDEX.get(target, '000300.SS')
    core = list(dict.fromkeys([target, index, 'XAUUSD', 'USDCNY']))
    if all(c in data.features for c in core):
        return [data.features.index(c) for c in core], 'target + local index + XAUUSD + USDCNY (duplicate target/index removed)'
    if require_macro:
        raise ValueError(f'Missing original VAR variables: {[c for c in core if c not in data.features]}. '
                         'Run python -m scripts.download_market_data; no financial variable is silently substituted.')
    return list(range(len(data.features))), 'workbook multivariate VAR (original macro variables unavailable)'
