import sys, numpy as np
sys.path.insert(0, '/Users/zhangminli/Library/CloudStorage/坚果云-youyangstrong@foxmail.com/博士学习/博一第一学期/大数据与人工智能/图像分类作业/work')
from util import W
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

d50 = np.load(W+'feat_r50_224.npz'); d18=np.load(W+'feat_r18_224.npz')
y = d50['y']; n=len(y)
prior=np.bincount(y)/n; logp=np.log(prior)
X=np.hstack([d50['l3'],d18['l3']])[:n]

def adj(p,tau): return (np.log(np.maximum(p,1e-12))-tau*logp).argmax(1)
def sc(yy,p):
    return max((f1_score(yy,adj(p,t),average='macro'),t) for t in np.arange(0,1.01,0.05))
def mk(): return make_pipeline(StandardScaler(),LogisticRegression(C=0.03,max_iter=5000))
def full_proba(m,Xq):
    p=np.zeros((len(Xq),10)); p[:,m.classes_]=m.predict_proba(Xq); return p

def run(l, u, thresh, w):
    m=mk().fit(X[l],y[l])
    pu=full_proba(m,X[u]); conf=pu.max(1); pl=pu.argmax(1)
    sel=conf>=thresh
    if sel.sum()==0: return m, 0
    X2=np.vstack([X[l],X[u][sel]]); y2=np.r_[y[l],pl[sel]]
    sw=np.r_[np.ones(len(l)),np.full(sel.sum(),w)]
    m2=mk().fit(X2,y2,logisticregression__sample_weight=sw)
    return m2, sel.sum()

res={}
for thresh in [0.5,0.7,0.9]:
    for w in [0.3,1.0,3.0]:
        oof=np.zeros((n,10)); nsel=[]
        for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
            rng=np.random.default_rng(0); u=rng.choice(a,size=len(a)//4,replace=False)
            l=np.setdiff1d(a,u)
            m,ns=run(l,u,thresh,w)
            oof[b]=full_proba(m,X[b]); nsel.append(ns)
        s,t=sc(y,oof)
        res[(thresh,w)]=(s,t,oof)
        print(f'thr {thresh} w {w}: F1 {s:.4f} tau {t:.2f} nsel {np.mean(nsel):.0f}',flush=True)
oof=np.zeros((n,10))
for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
    oof[b]=full_proba(mk().fit(X[a],y[a]),X[b])
s,t=sc(y,oof); print(f'baseline F1 {s:.4f} tau {t:.2f}')
best=max(res.items(),key=lambda kv:kv[1][0])
print('best',best[0],round(best[1][0],4))
np.save(W+'selftrain_oof.npy',best[1][2])
