import numpy as np, pandas as pd, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/zhangminli/Downloads/student_release/work')
exec(open('/Users/zhangminli/Downloads/student_release/work/solution.py').read().split("print('=== 覆盖率校准")[0])
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

te=pd.read_csv(D+'test.csv'); Fte,c9te=features(te)
Xtr=np.column_stack([np.log(c9tr),np.log(Ftr.wm),Ftr.r_last])
Xte=np.column_stack([np.log(c9te),np.log(Fte.wm),Fte.r_last])
Z=np.vstack([Xtr,Xte]); y=np.r_[np.zeros(len(Xtr)),np.ones(len(Xte))]
sc=StandardScaler().fit(Z); clf=LogisticRegression(C=1.0,max_iter=3000).fit(sc.transform(Z),y)
p=clf.predict_proba(sc.transform(Xtr))[:,1]
W=(p/(1-p))*(len(Xte)/len(Xtr)); W=W/W.mean()

def wmetrics(m_,L_,U_,pl_,ph_,w_):
    mae=np.average(np.abs(m_-(pl_+ph_)/2),weights=w_)
    mape=np.average(np.abs(m_-(pl_+ph_)/2)/m_,weights=w_)*100
    picp=np.average((pl_<=L_)&(U_<=ph_),weights=w_)*100
    ww=ph_-pl_; wt=U_-L_
    ws=np.average(2*np.abs(ww-wt)/(ww+wt+1e-12),weights=w_)*100
    return mae,mape,picp,ws

sh=oof()
print('=== 覆盖率校准 k 在「训练域」与「测试域加权」两个目标下的表现 ===')
for t in [91,92,93,94,95,96]:
    K,_=calib(sh,t); wv=sh*K/100*ctr_tr
    mt_u=metrics(m,L,U,ctr_tr-wv/2,ctr_tr+wv/2)
    mt_w=wmetrics(m,L,U,ctr_tr-wv/2,ctr_tr+wv/2,W)
    print(f'  k_t={t:4.0f} k={K:.3f} | 训练域 PICP {mt_u[2]:5.2f} WS {mt_u[3]:6.2f} S {score(*mt_u):5.2f} | 测试域 PICP {mt_w[2]:5.2f} WS {mt_w[3]:6.2f} S {score(*mt_w):5.2f}')

def rule(A,B,C):
    wv=(A+B*Ftr.wm.values+C*Ftr.r_last.values)/100*ctr_tr
    return ctr_tr-wv/2, ctr_tr+wv/2
def s_rule(A,B,C,idx=None):
    pl,ph=rule(A,B,C)
    if idx is None: return score(*wmetrics(m,L,U,pl,ph,W))
    return score(*wmetrics(m[idx],L[idx],U[idx],pl[idx],ph[idx],W[idx]))

rng=np.random.default_rng(0); perm=rng.permutation(len(Ftr)); h1,h2=perm[:221],perm[221:]
best=(-9,None)
for A in np.arange(1.0,4.51,0.25):
    for B in np.arange(2.0,3.61,0.10):
        for C in np.arange(-0.2,0.81,0.10):
            s=s_rule(A,B,C,h1)
            if s>best[0]: best=(s,(A,B,C))
A,B,C=best[1]
print(f'\n[直接优化] 半样本最优 A={A:.2f} B={B:.2f} C={C:.2f}: 优化集 {best[0]:.2f} | 验证集 {s_rule(A,B,C,h2):.2f} | 全样本 {s_rule(A,B,C):.2f}')
A0,B0,C0=2.9286,2.5157,0.2761
print(f'[分位回归]  A={A0:.3f} B={B0:.3f} C={C0:.3f}: 优化集 {s_rule(A0,B0,C0,h1):.2f} | 验证集 {s_rule(A0,B0,C0,h2):.2f} | 全样本 {s_rule(A0,B0,C0):.2f}')
np.save('/Users/zhangminli/Downloads/student_release/work/best_rule.npy', np.array([A,B,C]))
pl,ph=rule(A,B,C)
print('\n最优规则下训练域分数 %.2f'%score(*metrics(m,L,U,pl,ph)))
