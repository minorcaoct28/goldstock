"""Training-only normalization and the retained support-vector regressor."""
import numpy as np
from sklearn.svm import SVR


def design(data,a,b):
    mean=data.X[:a].mean(0);scale=np.maximum(data.X[:a].std(0),1e-6)
    z=(data.X[:b]-mean)/scale
    windows=np.lib.stride_tricks.sliding_window_view(z,96,axis=0).transpose(0,2,1)
    x=np.ascontiguousarray(windows[:b-96].reshape(b-96,-1))
    y=data.returns[96:a];ym=float(y.mean());ys=max(float(y.std()),1e-8)
    return x[:a-96],(y-ym)/ys,x[a-96:],dict(x_mean=mean,x_std=scale,target_mean=ym,target_std=ys)


def estimator(kind,cfg,seed=42):
    if kind!='SVR':raise ValueError('Only the retained SVR family is supported.')
    return SVR(cache_size=256,tol=1e-3,max_iter=100000,**cfg)
