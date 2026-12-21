import sys, numpy as np
sys.path.insert(0, '/Users/zhangminli/Library/CloudStorage/坚果云-youyangstrong@foxmail.com/博士学习/博一第一学期/大数据与人工智能/图像分类作业/work')
from util import W
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score

r18 = np.load(W + 'feat_r18_224.npz')
y = r18['y']; n = len(y)
prior = np.bincount(y) / n
CV = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), y))

def oof_proba(X, maker):
    oof = np.zeros((n, 10))
    for a, b in CV:
        m = make_pipeline(StandardScaler(), maker()).fit(X[a], y[a])
        oof[b] = m.predict_proba(X[b])
    return oof

def adj(p, tau):
    return (np.log(np.maximum(p, 1e-12)) - tau * np.log(prior)).argmax(1)

def score(name, p, save=False):
    base = f1_score(y, p.argmax(1), average='macro')
    res = [(f1_score(y, adj(p, t), average='macro'), t) for t in np.arange(0, 1.01, 0.05)]
    f, t = max(res)
    print(f'{name:34s} acc {accuracy_score(y,p.argmax(1)):.3f} F1 {base:.4f} -> {f:.4f} @tau {t:.2f}', flush=True)
    if save:
        np.save(W + name.replace('/', '_').replace(' ', '_') + '.npy', p)
    return f, t, p

feats = {'r18_avg': r18['avg'][:n], 'r18_l3': r18['l3'][:n]}
try:
    r50 = np.load(W + 'feat_r50_224.npz')
    feats['r50_avg'] = r50['avg'][:n]
    feats['r50_l3'] = r50['l3'][:n]
    feats['both'] = np.hstack([normalize(r18['avg'][:n]), normalize(r50['avg'][:n])])
    feats['both_all'] = np.hstack([normalize(r18['avg'][:n]), normalize(r18['l3'][:n]),
                                   normalize(r50['avg'][:n]), normalize(r50['l3'][:n])])
except FileNotFoundError:
    print('r50 not ready')

res = {}
for k, X in feats.items():
    for C in [0.03, 0.1, 0.3, 1.0, 3.0]:
        for cw in [None, 'balanced']:
            name = f'{k}_LR{C}_cw{int(cw is not None)}'
            p = oof_proba(X, lambda C=C, cw=cw: LogisticRegression(C=C, class_weight=cw, max_iter=5000))
            res[name] = score(name, p)
print('\nTop 10:')
for name, v in sorted(res.items(), key=lambda kv: -kv[1][0])[:10]:
    print(f'  {name:34s} {v[0]:.4f} tau {v[1]:.2f}')
