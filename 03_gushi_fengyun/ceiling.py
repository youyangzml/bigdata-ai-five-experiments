import numpy as np, pandas as pd, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/zhangminli/Downloads/student_release/work')
exec(open('/Users/zhangminli/Downloads/student_release/work/solution.py').read().split("print('=== 覆盖率校准")[0])

# 1) 理论上限: 若完全知道真实所需宽度 n(即预知第10日走势)
nreq_abs=2*np.maximum(ctr_tr-L,U-ctr_tr)
ws_oracle=np.mean(2*np.abs(nreq_abs-(U-L))/(nreq_abs+(U-L)))*100
mt_or=metrics(m,L,U,ctr_tr-nreq_abs/2,ctr_tr+nreq_abs/2)
print('ORACLE 宽度(预知第10日): PICP %.1f WS %.1f Score %.2f'%(mt_or[2],mt_or[3],score(*mt_or)))

# 2) 分数对 MAE / WS 的敏感性
base=metrics(m,L,U,np.zeros(1),np.zeros(1)) if False else None
def s_of(mae,ws,picp=95.0): return score(mae,mae/118.4*1.1628, picp, ws)
print('\n达到 Score=82 所需 (MAE, WS) 组合:')
for ws in [91,95,100,105,110,118]:
    # 解 MAE
    lo,hi=0.5,1.4
    for _ in range(60):
        mid=(lo+hi)/2; v=score(mid, mid*1.1628/1.3507, 95.0, ws)
        if v>82: hi=mid
        else: lo=mid
    print(f'  WS={ws:5.1f} -> 需要 MAE <= {hi:.4f} (当前 1.3507)')
for mae in [1.19,1.25,1.30,1.3507]:
    for _ in range(60):
        pass
    lo,hi=60,130
    for _ in range(60):
        mid=(lo+hi)/2; v=score(mae, mae*1.1628/1.3507, 95.0, mid)
        if v>82: hi=mid
        else: lo=mid
    print(f'  MAE={mae:.4f} -> 需要 WS <= {hi:.1f} (当前 118.4)')

# 3) 测试域同分布子集的指标 + 重要性加权
te=pd.read_csv(D+'test.csv'); Fte,c9te=features(te)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def ratio_weights(sel_tr, Xtr, Xte):
    Z=np.vstack([Xtr,Xte]); y=np.r_[np.zeros(len(Xtr)),np.ones(len(Xte))]
    sc=StandardScaler().fit(Z); m_=LogisticRegression(C=1.0,max_iter=2000).fit(sc.transform(Z),y)
    p=m_.predict_proba(sc.transform(Xtr))[:,1]
    w=(p/(1-p))*(len(Xte)/len(Xtr))
    return w
Xtr=np.column_stack([np.log(c9tr),np.log(Ftr.wm),Ftr.r_last])
Xte=np.column_stack([np.log(c9te),np.log(Fte.wm),Fte.r_last])
w=ratio_weights(None,Xtr,Xte); w=w/w.mean()
sh=oof(); K,mt=calib(sh,95.0)
wdt=sh*K/100*ctr_tr; pl=ctr_tr-wdt/2; ph=ctr_tr+wdt/2
def wmetrics(w):
    mae=np.average(np.abs(m-ctr_tr),weights=w)
    mape=np.average(np.abs(m-ctr_tr)/m,weights=w)*100
    picp=np.average((pl<=L)&(U<=ph),weights=w)*100
    ww=ph-pl; wt=U-L
    ws=np.average(2*np.abs(ww-wt)/(ww+wt+1e-12),weights=w)*100
    return mae,mape,picp,ws
mw=wmetrics(w)
print('\n=== 测试域重要性加权 OOF (权重视为测试集分布) ===')
print('MAE %.4f | MAPE %.4f%% | PICP %.2f%% | WSMAPE %.2f%% | Score %.2f'%(*mw,score(*mw)))
print('加权后均价 %.1f (test %.1f, train %.1f)'%(np.average(c9tr,weights=w),c9te.mean(),c9tr.mean()))
print('权重分位',np.round(np.percentile(w,[5,50,95]),2))
