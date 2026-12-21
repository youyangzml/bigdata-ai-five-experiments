import pandas as pd, numpy as np, warnings
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings('ignore')
X=pd.read_pickle('bl_Xtr.pkl'); Xte=pd.read_pickle('bl_Xte.pkl'); y=pd.read_pickle('bl_ytr.pkl'); te=pd.read_pickle('bl_te.pkl')
def met(yo,yd,po,pd_):
    wo=np.abs(po-yo).sum()/yo.sum(); wd=np.abs(pd_-yd).sum()/yd.sum(); return round(wo*100,3),round(wd*100,3),round(100*(1-.5*wo-.5*wd),2)
# holdout alpha 3000
cut=2000; ti=np.arange(cut); vi=np.arange(cut,len(X))
res={}
for a in [3000]:
    po=[];pd_=[]
    for tgt in ['target_output','target_duration']:
        pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=a))
        pipe.fit(X.iloc[ti], y[tgt].iloc[ti]); res[tgt]=pipe
        print(tgt,'alpha',a,'holdout', met(y.target_output.iloc[vi].values,y.target_duration.iloc[vi].values,
              pipe.predict(X.iloc[vi]) if tgt=='target_output' else res['target_output'].predict(X.iloc[vi]),
              pipe.predict(X.iloc[vi]) if tgt=='target_duration' else res['target_output'].predict(X.iloc[vi])))
# refit full
po=[];pd_=[]
for tgt in ['target_output','target_duration']:
    pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=3000))
    pipe.fit(X, y[tgt]); po.append(pipe.predict(Xte)) if False else None
    (po if tgt=='target_output' else pd_).append(pipe.predict(Xte))
po=po[0]; pd_=pd_[0]
out=pd.DataFrame({'sample_id':te['sample_id'].values,'pred_output':po,'pred_duration':pd_})
out.to_csv('bl_result_final.csv', index=False, float_format='%.6f')
print('test pred stats', out.describe().round(2).to_string())
# compare with existing
old=pd.read_csv('/Users/zhangminli/Library/CloudStorage/坚果云-youyangstrong@foxmail.com/博士学习/博一第一学期/大数据与人工智能/百炼成钢/result_zml20260917.csv')
print('old corr', np.corrcoef(old.pred_output, po)[0,1], np.corrcoef(old.pred_duration,pd_)[0,1])
