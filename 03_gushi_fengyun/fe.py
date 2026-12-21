import numpy as np, pandas as pd

def build(df):
    n=len(df)
    o=np.column_stack([df[f'day{i}_open'].values for i in range(1,10)])
    h=np.column_stack([df[f'day{i}_high'].values for i in range(1,10)])
    l=np.column_stack([df[f'day{i}_low'].values for i in range(1,10)])
    c=np.column_stack([df[f'day{i}_close'].values for i in range(1,10)])
    c9=c[:,-1]
    X={}
    w=(h-l)/c9[:,None]                     # width per day
    body=(c-o)/c9[:,None]
    up=(h-np.maximum(o,c))/c9[:,None]
    dn=(np.minimum(o,c)-l)/c9[:,None]
    rng=np.maximum(h-l,1e-9)
    pos=(c-l)/rng                           # close position in range
    ret=c[:,1:]/c[:,:-1]-1
    gap=o[:,1:]/c[:,:-1]-1
    X['ret9']=c[:,-1]/c[:,0]-1
    X['ret_std']=ret.std(axis=1)
    X['ret_mean']=ret.mean(axis=1)
    X['ret_last']=ret[:,-1]
    X['ret_last3']=c[:,-1]/c[:,-4]-1
    X['absret_mean']=np.abs(ret).mean(axis=1)
    X['absret_last']=np.abs(ret[:,-1])
    X['ret_skew']=pd.DataFrame(ret).skew(axis=1).fillna(0).values
    X['up_days']=(ret>0).sum(axis=1)
    X['w_mean']=w.mean(axis=1)
    X['w_std']=w.std(axis=1)
    X['w_last']=w[:,-1]
    X['w_last3']=w[:,-3:].mean(axis=1)
    X['w_first3']=w[:,:3].mean(axis=1)
    X['w_max']=w.max(axis=1)
    X['w_med']=np.median(w,axis=1)
    X['w_ratio_last']=w[:,-1]/(w.mean(axis=1)+1e-9)
    X['w_ratio_recent']=w[:,-3:].mean(axis=1)/(w.mean(axis=1)+1e-9)
    X['w_trend']=w[:,-3:].mean(axis=1)-w[:,:3].mean(axis=1)
    X['body_mean']=body.mean(axis=1)
    X['absbody_mean']=np.abs(body).mean(axis=1)
    X['body_last']=body[:,-1]
    X['body_sum3']=body[:,-3:].sum(axis=1)
    X['up_sh_mean']=up.mean(axis=1)
    X['dn_sh_mean']=dn.mean(axis=1)
    X['pos_mean']=pos.mean(axis=1)
    X['pos_last']=pos[:,-1]
    X['pos_last3']=pos[:,-3:].mean(axis=1)
    X['gap_std']=gap.std(axis=1)
    X['gap_mean']=gap.mean(axis=1)
    X['gap_last']=gap[:,-1]
    X['gap_absmean']=np.abs(gap).mean(axis=1)
    # where is close9 vs range / vs mean
    X['c_vs_w']=(c9-(h[:,-1]+l[:,-1])/2)/(w.mean(axis=1)+1e-9)
    X['c_vs_med']=(c9-np.median(c,axis=1))/(w.mean(axis=1)+1e-9)
    X['c_vs_mean']=(c9-c.mean(axis=1))/(w.mean(axis=1)+1e-9)
    X['c_vs_ma3']=(c9-c[:,-3:].mean(axis=1))/(w.mean(axis=1)+1e-9)
    X['c_vs_max']=(c9-c.max(axis=1))/(w.mean(axis=1)+1e-9)
    X['c_vs_min']=(c9-c.min(axis=1))/(w.mean(axis=1)+1e-9)
    # parkinson / garman-klass vol
    X['park']=np.sqrt((np.log(h/l)**2).mean(axis=1)/(4*np.log(2)))
    hl=np.log(h/l); co=np.log(c/o)
    X['gk']=np.sqrt((0.5*hl**2-(2*np.log(2)-1)*co**2).mean(axis=1))
    X['ret_ac1']=[np.corrcoef(r[:-1],r[1:])[0,1] if r.std()>0 else 0 for r in ret]
    # slope of close (normalized)
    t=np.arange(9)-4
    X['slope']=(c@t)/(t@t)/c9
    # distance from c9 to 9-day high/low in width units
    X['dist_hi']=(c.max(axis=1)-c9)/(c9*w.mean(axis=1)+1e-9)
    X['dist_lo']=(c9-c.min(axis=1))/(c9*w.mean(axis=1)+1e-9)
    # volatility ratio: recent 3 vs 6
    X['vol_ratio']=ret[:,-3:].std(axis=1)/(ret.std(axis=1)+1e-9)
    # intraday range expansion last day
    X['range_exp']=w[:,-1]/(np.median(w,axis=1)+1e-9)
    out=pd.DataFrame(X)
    return out.replace([np.inf,-np.inf],0).fillna(0), c9, w.mean(axis=1), w[:,-1], h, l, c
