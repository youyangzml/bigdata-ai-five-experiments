import sys, itertools, numpy as np
sys.path.insert(0, '/Users/zhangminli/Library/CloudStorage/坚果云-youyangstrong@foxmail.com/博士学习/博一第一学期/大数据与人工智能/图像分类作业/work')
from util import W
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score

r18 = np.load(W + 'feat_r18_224.npz'); r50 = np.load(W + 'feat_r50_224.npz')
y = r18['y']; n = len(y)
prior = np.bincount(y) / n; logp = np.log(prior)
CV = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), y))

def adj(p, tau): return (np.log(np.maximum(p,1e-12)) - tau*logp).argmax(1)
def score(p, yy=y):
    vals = [(f1_score(yy, adj(p,t), average='macro'), t) for t in np.arange(0,1.01,0.05)]
    return max(vals)

def oof(X, maker):
    o = np.zeros((n,10))
    for a,b in CV:
        m = make_pipeline(StandardScaler(), maker()).fit(X[a],y[a])
        o[b] = m.predict_proba(X[b])
    return o

sets = {
 'r50l3': r50['l3'], 'r50avg': r50['avg'], 'r18l3': r18['l3'], 'r18avg': r18['avg'],
 'l3both': np.hstack([r18['l3'],r50['l3']]),
 'norm_l3both': normalize(np.hstack([r18['l3'],r50['l3']])),
 'all': np.hstack([r18['l3'],r18['avg'],r50['l3'],r50['avg']]),
}
models = {}
for sn, X in sets.items():
    for C in [0.03, 0.3]:
        models[f'{sn}_LR{C}'] = (X[:n], lambda C=C: LogisticRegression(C=C,max_iter=5000))
    for C in [1,10,100]:
        for gamma in ['scale',0.001,0.01]:
            models[f'{sn}_SVC{C}_{gamma}'] = (X[:n], lambda C=C,g=gamma: SVC(C=C,gamma=g,probability=True,random_state=0))
    for k in [1,3,5,10]:
        models[f'{sn}_KNN{k}'] = (X[:n], lambda k=k: KNeighborsClassifier(k,weights='distance'))
    models[f'{sn}_LDA'] = (X[:n], lambda: LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
    models[f'{sn}_RF'] = (X[:n], lambda: RandomForestClassifier(300,min_samples_leaf=2,random_state=0,n_jobs=4))

res = {}
for name,(X,mk) in models.items():
    p = oof(X,mk)
    sc,t = score(p)
    res[name] = (sc,t,p)
    if sc > 0.48:
        print(f'{name:26s} F1 {sc:.4f} tau {t:.2f} acc {accuracy_score(y,p.argmax(1)):.3f}', flush=True)

tops = sorted(res.items(), key=lambda kv:-kv[1][0])[:8]
print('\nTop models:', [(k,round(v[0],4)) for k,v in tops])
best=(-1,None,None)
for r in range(2,5):
    for comb in itertools.combinations([t[0] for t in tops], r):
        p = np.mean([res[k][2] for k in comb],0)
        s,t = score(p)
        if s[0]>best[0]: best=(s[0],comb,t[1])
print(f'best ensemble {best[1]} F1 {best[0]:.4f} tau {best[2]:.2f}')
np.save(W+'best_ensemble_oof.npy', np.mean([res[k][2] for k in best[1]],0))
