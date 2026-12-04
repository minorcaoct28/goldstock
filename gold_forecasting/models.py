"""VAR and neural estimators. No data reads, training, or output writes at import."""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def lag_design(values, indices, lag):
    indices = np.asarray(indices, dtype=int)
    if indices.min() < lag:
        raise ValueError('VAR indices precede the required lag history.')
    return np.concatenate([values[indices-j] for j in range(1,lag+1)], axis=1)


@dataclass
class VARFit:
    lag: int
    alpha: float
    mean: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    train_end: int

    def predict(self, values, indices):
        z = (lag_design(values, indices, self.lag)-self.mean)/self.scale
        return np.column_stack([np.ones(len(z)),z]) @ self.beta

    def save(self, path):
        np.savez(path, lag=self.lag, alpha=self.alpha, mean=self.mean, scale=self.scale,
                 beta=self.beta, train_end=self.train_end)


def fit_var(values, end, lag=1, alpha=.1, common_start=None):
    start = max(lag, common_start or lag)
    x = lag_design(values, np.arange(start,end), lag)
    y = np.asarray(values[start:end], dtype=float)
    if len(x) <= x.shape[1]+2:
        raise ValueError('Too few training observations for this VAR order.')
    mu, sd = x.mean(0), np.maximum(x.std(0),1e-8)
    z = np.column_stack([np.ones(len(x)),(x-mu)/sd])
    # Objective: (1/n)||Y-ZB||_F^2 + alpha||B_nonintercept||_F^2.
    if alpha == 0:
        beta = np.linalg.lstsq(z,y,rcond=None)[0]
    else:
        penalty = np.eye(z.shape[1])*alpha*len(z)
        penalty[0,0] = 0
        beta = np.linalg.solve(z.T@z+penalty,z.T@y)
    return VARFit(lag,float(alpha),mu,sd,beta,end)


def select_var(values, end, target_index, maxlag=5, alphas=(.01,.1,1.0)):
    """BIC lag choice, then positive ridge alpha choice on inner forward folds."""
    if not alphas or any(a <= 0 for a in alphas):
        raise ValueError('Ridge candidates must have positive penalties; OLS is a separately named model.')
    k = values.shape[1]
    maxlag = min(maxlag, max(1,(end-5)//(k+2)))
    criteria = []
    for lag in range(1,maxlag+1):
        fit = fit_var(values,end,lag,0,common_start=maxlag)
        e = values[maxlag:end]-fit.predict(values,np.arange(maxlag,end))
        cov = e.T@e/len(e)
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            # Singular systems do not have an ordinary full-rank VAR likelihood.
            logdet = float('inf')
        parameters = k*(k*lag+1)
        criteria.append(dict(lag=lag,aic=float(logdet+2*parameters/len(e)),
                             bic=float(logdet+np.log(len(e))*parameters/len(e)),nobs=len(e)))
    finite = [r for r in criteria if np.isfinite(r['bic'])]
    if not finite:
        raise ValueError('Singular VAR covariance; inspect redundant variables or obtain macro series.')
    lag = min(finite,key=lambda r:r['bic'])['lag']
    inner = np.linspace(max(int(end*.5),k*lag+lag+5),end,4,dtype=int)
    if inner[0] >= end-3 or np.min(np.diff(inner)) < 1:
        raise ValueError('Insufficient data for ridge inner forward validation.')
    scores = []
    for alpha in alphas:
        total, count = 0., 0
        for a,b in zip(inner[:-1],inner[1:]):
            fit = fit_var(values,int(a),lag,alpha)
            p = fit.predict(values,np.arange(a,b))[:,target_index]
            total += float(np.sum((p-values[a:b,target_index])**2))
            count += int(b-a)
        scores.append(dict(alpha=float(alpha),inner_validation_return_mse=total/count))
    chosen = min(scores,key=lambda x:x['inner_validation_return_mse'])['alpha']
    # Undefined likelihoods are serialized explicitly rather than Infinity.
    for r in criteria:
        for metric in ('aic','bic'):
            if not np.isfinite(r[metric]):
                r[metric] = None
    return fit_var(values,end,lag,chosen), dict(
        lag_rule='minimum training-only OLS BIC on common sample; orders 1..maxlag',
        alpha_rule='minimum inner expanding-validation log-return MSE; positive ridge only',
        maxlag=maxlag,criteria=criteria,alpha_search=scores,lag=lag,alpha=chosen,
        inner_folds=[dict(train_end=int(a),validation_end=int(b)) for a,b in zip(inner[:-1],inner[1:])])


def prequential_residuals(values, end, first, target_index, maxlag=5, alphas=(.01,.1,1.), block=128):
    """Each label t is predicted by a coefficient fit and selection based only on rows <t."""
    forecasts = np.full(end,np.nan)
    logs = []
    lag = alpha = None
    for t in range(first,end):
        if (t-first) % block == 0:
            _, selected = select_var(values,t,target_index,maxlag,alphas)
            lag,alpha = selected['lag'],selected['alpha']
            logs.append(dict(target_index=t,selection_last_index=t-1,lag=lag,alpha=alpha))
        fit = fit_var(values,t,lag,alpha)
        forecasts[t] = fit.predict(values,np.array([t]))[0,target_index]
    return values[:end,target_index]-forecasts,forecasts,logs


@dataclass(frozen=True)
class NeuralConfig:
    d_model: int = 32
    cnn_channels: int = 4
    heads: int = 4
    layers: int = 2
    ff: int = 64
    dropout: float = .1
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch: int = 64


class VariableEncoder(nn.Module):
    """Shared temporal CNN per variable; distinct histories become variate tokens."""
    def __init__(self,n_features,lookback,target_index,cfg,use_cnn=True,use_transformer=True):
        super().__init__()
        self.n_features,self.lookback,self.target_index = n_features,lookback,target_index
        self.use_transformer = use_transformer
        self.temporal = nn.Sequential(nn.Conv1d(1,cfg.cnn_channels,3,padding=1),nn.GELU(),
                                      nn.Conv1d(cfg.cnn_channels,cfg.cnn_channels,3,padding=1),
                                      nn.GELU()) if use_cnn else nn.Identity()
        self.embed = nn.Linear(lookback*(cfg.cnn_channels if use_cnn else 1),cfg.d_model)
        if use_transformer:
            layer = nn.TransformerEncoderLayer(cfg.d_model,cfg.heads,cfg.ff,dropout=cfg.dropout,
                                               activation='gelu',batch_first=True,norm_first=True)
            self.encoder = nn.TransformerEncoder(layer,cfg.layers,enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(cfg.d_model),nn.Linear(cfg.d_model,1))
        else:
            self.encoder = nn.Identity()
            self.head = nn.Sequential(nn.Flatten(1),nn.Linear(n_features*cfg.d_model,cfg.d_model),
                                      nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(cfg.d_model,1))

    def tokens(self,x):
        b,l,f = x.shape
        if (l,f) != (self.lookback,self.n_features):
            raise ValueError('Unexpected input window/feature shape.')
        histories = x.transpose(1,2).reshape(b*f,1,l)
        return self.embed(self.temporal(histories).flatten(1)).reshape(b,f,-1)

    def forward(self,x):
        tokens = self.encoder(self.tokens(x))
        return self.head(tokens[:,self.target_index] if self.use_transformer else tokens).squeeze(-1)


class LSTMModel(nn.Module):
    def __init__(self,n_features,cfg):
        super().__init__()
        self.lstm = nn.LSTM(n_features,cfg.d_model,num_layers=cfg.layers,dropout=cfg.dropout,batch_first=True)
        self.head = nn.Linear(cfg.d_model,1)

    def forward(self,x):
        return self.head(self.lstm(x)[0][:,-1]).squeeze(-1)


class WindowDataset(Dataset):
    def __init__(self,x,indices,y=None):
        self.x,self.indices,self.y = x,np.asarray(indices),y
        self.lookback = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,i):
        t = int(self.indices[i])
        window = self.x[t-self.lookback:t]
        return window if self.y is None else (window,self.y[t])


def predict_neural(model,x,indices,lookback,mean,scale,batch=128):
    ds = WindowDataset(x,indices)
    ds.lookback = lookback
    loader = DataLoader(ds,batch_size=batch,shuffle=False)
    predictions = []
    model.eval()
    with torch.no_grad():
        for xb in loader:
            predictions.append(model(xb).cpu().numpy().astype(float)*scale+mean)
    return np.concatenate(predictions)


def train_neural(x,labels,end,stop,lookback,target_index,kind,cfg,seed,epochs,
                 validation_target=None,validation_base=None):
    seed_everything(seed)
    mu,sd = x[:end].mean(0),np.maximum(x[:end].std(0),1e-6)
    z = torch.tensor((x[:stop]-mu)/sd,dtype=torch.float32)
    train_indices = np.arange(lookback,end)
    if not np.isfinite(labels[train_indices]).all():
        raise ValueError('Non-finite training labels; do not replace unknown residuals with zero.')
    ym,ys = float(np.mean(labels[train_indices])),max(float(np.std(labels[train_indices])),1e-8)
    yt = torch.tensor((labels-ym)/ys,dtype=torch.float32)
    ds = WindowDataset(z,train_indices,yt)
    ds.lookback = lookback
    loader = DataLoader(ds,batch_size=cfg.batch,shuffle=True,generator=torch.Generator().manual_seed(seed))
    if kind == 'lstm':
        model = LSTMModel(x.shape[1],cfg)
    else:
        model = VariableEncoder(x.shape[1],lookback,target_index,cfg,
                                use_cnn=kind != 'without_cnn',use_transformer=kind != 'without_itransformer')
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    loss = nn.HuberLoss(delta=1.)
    history,by_epoch = [],[]
    for epoch in range(1,epochs+1):
        model.train()
        total = 0.
        for xb,yb in loader:
            optimizer.zero_grad(set_to_none=True)
            value = loss(model(xb),yb)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total += value.item()*len(xb)
        row = dict(epoch=epoch,training_huber=total/len(ds))
        if validation_target is not None:
            prediction = predict_neural(model,z,np.arange(end,stop),lookback,ym,ys,cfg.batch)
            by_epoch.append(prediction)
            combined = prediction+(0. if validation_base is None else validation_base)
            row['validation_return_mse'] = float(np.mean((combined-validation_target)**2))
        history.append(row)
    final = predict_neural(model,z,np.arange(end,stop),lookback,ym,ys,cfg.batch)
    parameters = dict(x_mean=mu,x_std=sd,target_mean=ym,target_std=ys)
    return final,model,parameters,history,np.asarray(by_epoch)


def save_neural(path,model,parameters,cfg,selection,features,target_index,lookback):
    torch.save(dict(state_dict=model.state_dict(),parameters=parameters,config=asdict(cfg),
                    selection=selection,features=features,target_index=target_index,lookback=lookback),path)
