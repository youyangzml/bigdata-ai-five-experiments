import pandas as pd, numpy as np
import os, sys
base=os.environ.get('BAILIAN_DATA', sys.argv[1] if len(sys.argv)>1 else './student_package') + os.sep

def load():
    tr=pd.read_csv(base+'samples_train.csv', parse_dates=['reference_time'])
    te=pd.read_csv(base+'samples_test.csv', parse_dates=['reference_time'])
    ph=pd.read_csv(base+'process_hourly.csv', parse_dates=['timestamp']).sort_values('timestamp').reset_index(drop=True)
    ev=pd.read_csv(base+'event_records.csv', parse_dates=['event_time']).sort_values('event_time').reset_index(drop=True)
    hi=pd.read_csv(base+'history.csv', parse_dates=['reference_time','end_time']).sort_values('end_time').reset_index(drop=True)
    return tr,te,ph,ev,hi

PC=[f'process_f{i:02d}' for i in range(1,17)]
EC=[f'event_f{i:02d}' for i in range(1,6)]

def build(df, ph, ev, hi, pcols=PC, ecols=EC, use_hist=True, use_event=True):
    t = df['reference_time'].values.astype('datetime64[s]').astype('int64')  # seconds
    out={}
    # ---------- process hourly ----------
    ts = ph['timestamp'].values.astype('datetime64[s]').astype('int64')
    X = ph[pcols].values.astype(np.float64)
    cs = np.vstack([np.zeros((1,X.shape[1])), np.cumsum(X,0)])
    idx = np.searchsorted(ts, t, side='right')-1  # last row <= t
    last = X[idx]
    for j,c in enumerate(pcols):
        out[f'{c}_last']=last[:,j]
    for w in [6,24,72,168,336]:
        tw = t - w*3600
        i0 = np.searchsorted(ts, tw, side='right')
        sm = cs[idx+1]-cs[i0]
        cnt = np.maximum(idx+1-i0,1)[:,None]
        mean = sm/cnt
        for j,c in enumerate(pcols):
            out[f'{c}_m{w}']=mean[:,j]
        if w in (24,168):
            # std
            cs2 = np.vstack([np.zeros((1,X.shape[1])), np.cumsum(X*X,0)])
            m2=(cs2[idx+1]-cs2[i0])/cnt
            std=np.sqrt(np.maximum(m2-mean*mean,0))
            for j,c in enumerate(pcols):
                out[f'{c}_s{w}']=std[:,j]
    # trend diffs (last vs 24h/168h mean, and lagged value)
    for c in ['process_f01','process_f04','process_f10','process_f14']:
        out[f'{c}_d24']=out[f'{c}_last']-out[f'{c}_m24']
        out[f'{c}_d168']=out[f'{c}_last']-out[f'{c}_m168']
    # ---------- event records ----------
    if use_event:
        ets=ev['event_time'].values.astype('datetime64[s]').astype('int64')
        E=ev[ecols].values.astype(np.float64)
        ei=np.searchsorted(ets,t,side='right')-1
        e_last=E[np.maximum(ei,0)]; e_last[ei<0]=np.nan
        out['ev_age_min']=(t-ets[np.maximum(ei,0)])/60.0; out['ev_age_min'][ei<0]=1e5
        csE=np.vstack([np.zeros((1,E.shape[1])),np.cumsum(E,0)])
        for w in [24,72,168]:
            i0=np.searchsorted(ets,t-w*3600,side='right')
            cnt=np.maximum(ei+1-i0,1)[:,None]
            m=(csE[ei+1]-csE[i0])/cnt
            out[f'ev_cnt{w}']=(ei+1-i0).astype(float)
            for j,c in enumerate(ecols):
                out[f'{c}_m{w}']=m[:,j]
        for j,c in enumerate(ecols):
            out[f'{c}_last']=e_last[:,j]
    # ---------- history (ended batches only) ----------
    if use_hist:
        hts=hi['end_time'].values.astype('datetime64[s]').astype('int64')
        hp=np.searchsorted(hts,t,side='right')-1  # last ended index
        valid=hp>=0
        hcols=['target_output','target_duration','aux_duration_01','aux_duration_02','aux_count_01']
        Hh=hi[hcols].values.astype(float)
        out['h_count']=(hp+1).astype(float)
        out['h_age_min']=(t-hts[np.maximum(hp,0)])/60.0; out['h_age_min'][~valid]=1e5
        for j,c in enumerate(hcols):
            out[f'h_last_{c}']=np.where(valid,Hh[np.maximum(hp,0),j],np.nan)
        csH=np.vstack([np.zeros((1,Hh.shape[1])),np.cumsum(Hh,0)])
        for k in [3,10,30]:
            i0=np.maximum(hp+1-k,0)
            cnt=np.maximum(hp+1-i0,1)[:,None]
            m=(csH[hp+1]-csH[i0])/cnt
            for j,c in enumerate(hcols):
                out[f'h_m{k}_{c}']=np.where(valid,m[:,j],np.nan)
        # batches ended in last 24h / 7d
        for w in [24,168]:
            i0=np.searchsorted(hts,t-w*3600,side='right')
            out[f'h_cnt{w}']=(hp+1-i0).astype(float)
        out['h_prev_line']=(hi['line_id'].iloc[np.maximum(hp,0)].values=='L1').astype(float)
        out['h_prev_line'][~valid]=np.nan
    # calendar / meta
    rt=pd.to_datetime(df['reference_time'])
    out['hour']=rt.dt.hour.values; out['dow']=rt.dt.dayofweek.values
    out['hour_sin']=np.sin(2*np.pi*out['hour']/24); out['hour_cos']=np.cos(2*np.pi*out['hour']/24)
    out['dow_sin']=np.sin(2*np.pi*out['dow']/7); out['dow_cos']=np.cos(2*np.pi*out['dow']/7)
    out['is_L1']=(df['line_id'].values=='L1').astype(float)
    out['minute']=rt.dt.minute.values
    return pd.DataFrame(out, index=df.index), idx, hp

if __name__=='__main__':
    tr,te,ph,ev,hi=load()
    Xtr,_,_=build(tr,ph,ev,hi)
    Xte,_,_=build(te,ph,ev,hi)
    print(Xtr.shape, Xte.shape)
    print(Xtr.isna().sum().sum(), Xte.isna().sum().sum())
    Xtr.to_pickle('bl_Xtr.pkl'); Xte.to_pickle('bl_Xte.pkl')
    tr[['target_output','target_duration','reference_time','line_id']].to_pickle('bl_ytr.pkl')
    te[['sample_id','reference_time']].to_pickle('bl_te.pkl')
    print('saved')
