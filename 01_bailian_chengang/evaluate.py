import pandas as pd, numpy as np, lightgbm as lgb, xgboost as xgb, warnings
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings('ignore')
X=pd.read_pickle('bl_Xtr.pkl'); y=pd.read_pickle('bl_ytr.pkl'); n=len(X)
def m(yo,yd,po,pd_):
    wo=np.abs(po-yo).sum()/yo.sum(); wd=np.abs(pd_-yd).sum()/yd.sum(); return wo*100,wd*100,100*(1-.5*wo-.5*wd)
def fit_lgb(Xa,ya,Xb,params):
    p=0
    for s in range(3):
        p=p+lgb.LGBMRegressor(**{**params,'random_state':s}).fit(Xa,ya).predict(Xb)/3
    return p
params=dict(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, objective='l1', verbose=-1, n_jobs=6)
def run_alpha(a):
    def f(Xa,ya,Xb):
        return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=a)).fit(Xa,ya).predict(Xb)
    return f
def lgb_full():
    return lambda Xa,ya,Xb: fit_lgb(Xa,ya,Xb,params)
def lgb_hist():
    cols=[c for c in X.columns if c.startswith('h_') or c in ['is_L1','hour_sin','hour_cos','dow_sin','dow_cos']]
    return lambda Xa,ya,Xb: fit_lgb(Xa[cols],ya,Xb[cols],params)
def xgb_full():
    return lambda Xa,ya,Xb: xgb.XGBRegressor(n_estimators=600,learning_rate=0.03,max_depth=3,subsample=0.8,colsample_bytree=0.7,reg_lambda=1.0,objective='reg:absoluteerror',n_jobs=6,random_state=0).fit(Xa,ya).predict(Xb)
def mean_f():
    return lambda Xa,ya,Xb: np.full(len(Xb),ya.mean())
models={'mean':mean_f(),'prev':None,'ridge1':run_alpha(1),'ridge100':run_alpha(100),'ridge1000':run_alpha(1000),'ridge3000':run_alpha(3000),'lgb_l1':lgb_full(),'lgb_l2':lambda Xa,ya,Xb: fit_lgb(Xa,ya,Xb,{**params,'objective':'l2'}),'lgb_hist':lgb_hist(),'xgb_l1':xgb_full()}
print('%-12s | holdout WMAPE_o WMAPE_d score | folds avg score (avg WMAPE_o / d)'%'model')
rows=[]
for name,f in models.items():
    if name=='prev':
        # prev batch lag baseline
        out_pred=[]; dur_pred=[]
        for cut,vi in [(2000,range(2000,n)),(1200,range(1200,1625)),(1600,range(1600,2025)),(2000,None)]:
            pass
        continue
    res={}
    for tgt in ['target_output','target_duration']:
        ti=np.arange(2000); vi=np.arange(2000,n)
        res[tgt]=f(X.iloc[ti],y[tgt].iloc[ti],X.iloc[vi])
    wo,wd,sc=m(y.target_output.iloc[2000:].values,y.target_duration.iloc[2000:].values,res['target_output'],res['target_duration'])
    fs=[]
    for cut in [1200,1600,2000]:
        vi=np.arange(cut,min(cut+425,n)); ti=np.arange(cut)
        po=f(X.iloc[ti],y.target_output.iloc[ti],X.iloc[vi]); pd_=f(X.iloc[ti],y.target_duration.iloc[ti],X.iloc[vi])
        fs.append(m(y.target_output.iloc[vi].values,y.target_duration.iloc[vi].values,po,pd_))
    print('%-12s | %6.2f %6.2f %6.2f | %.2f (%.2f/%.2f)'%(name,wo,wd,sc,np.mean([x[2] for x in fs]),np.mean([x[0] for x in fs]),np.mean([x[1] for x in fs])))
    rows.append((name,wo,wd,sc,np.mean([x[2] for x in fs])))
# final alpha3000 holdout exact + test predictions
f=run_alpha(3000); po=f(X.iloc[:2000],y.target_output.iloc[:2000],X.iloc[2000:]); pd_=f(X.iloc[:2000],y.target_duration.iloc[:2000],X.iloc[2000:])
print('final ridge3000 holdout', ['%.3f'%v for v in m(y.target_output.iloc[2000:].values,y.target_duration.iloc[2000:].values,po,pd_)])
# prev-batch baseline holdout
for cut in [2000]:
    vi=np.arange(cut,n); yo=y.target_output.values; yd=y.target_duration.values
    po=np.r_[yo[cut-1],yo[cut:-1]]; pd_=np.r_[yd[cut-1],yd[cut:-1]]
    print('prev batch holdout', ['%.3f'%v for v in m(yo[vi],yd[vi],po,pd_)])
