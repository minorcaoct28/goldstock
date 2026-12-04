"""Paired forecasting metrics with descriptive direction uncertainty."""
from __future__ import annotations

import numpy as np
from scipy import stats


def r2(actual,prediction):
    denominator = float(np.sum((actual-np.mean(actual))**2))
    return None if denominator == 0 else float(1-np.sum((actual-prediction)**2)/denominator)


def metrics(actual_return,pred_return,previous_close,actual_close):
    a,p,prev,price = [np.asarray(v,dtype=float) for v in (actual_return,pred_return,previous_close,actual_close)]
    if not (len(a)==len(p)==len(prev)==len(price)) or not all(np.isfinite(v).all() for v in (a,p,prev,price)):
        raise ValueError('Metrics need finite, paired predictions on identical dates.')
    phat = prev*np.exp(p)
    if not np.isfinite(phat).all():
        raise ValueError('Non-finite reconstructed prices; report model divergence.')
    error = phat-price
    correct = int(np.sum(np.sign(a)==np.sign(p)))
    n = len(a)
    z = stats.norm.ppf(.975)
    proportion = correct/n
    center = (proportion+z*z/(2*n))/(1+z*z/n)
    radius = z*np.sqrt(proportion*(1-proportion)/n+z*z/(4*n*n))/(1+z*z/n)
    naive_mse = float(np.mean((prev-price)**2))
    result = dict(n=n,return_mae=float(np.mean(np.abs(a-p))),return_rmse=float(np.sqrt(np.mean((a-p)**2))),
                  price_mae=float(np.mean(np.abs(error))),price_rmse=float(np.sqrt(np.mean(error**2))),
                  price_mape_percent=float(np.mean(np.abs(error/price))*100),price_r2=r2(price,phat),
                  price_smape_percent=float(np.mean(2*np.abs(error)/(np.abs(price)+np.abs(phat)))*100),
                  price_mse_skill_vs_previous_close=None if naive_mse==0 else float(1-np.mean(error**2)/naive_mse),
                  direction_correct=correct,direction_accuracy_percent=proportion*100,
                  direction_wilson_low_percent=float((center-radius)*100),
                  direction_wilson_high_percent=float((center+radius)*100),
                  direction_interval_note='Wilson descriptive interval; serial dependence not adjusted',
                  zero_actual_count=int(np.sum(a==0)),zero_predicted_count=int(np.sum(p==0)))
    return result,phat

