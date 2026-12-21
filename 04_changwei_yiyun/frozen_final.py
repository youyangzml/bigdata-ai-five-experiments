import sys, numpy as np
sys.path.insert(0, '/Users/zhangminli/Library/CloudStorage/坚果云-youyangstrong@foxmail.com/博士学习/博一第一学期/大数据与人工智能/图像分类作业/work')
from util import W
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score

r18 = np.load(W + 'feat_r18_224.npz')
r50 = np.load(W + 'feat_r50_224.npz')
y = r18['y']; n = len(y)
prior = np.bincount(y) / n
CV = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), y))

def adj(p, tau):
    return (np.log(np.maximum(p, 1e-12)) - tau * np.log(prior)).argmax(1)

def run(name, Xfull, maker):
    X = Xfull[:n]
    oof = np.zeros((n, 10))
    for a, b in CV:
        m = make_pipeline(StandardScaler(), maker()).fit(X[a], y[a])
        oof[b] = m.predict_proba(X[b])
    m = make_pipeline(StandardScaler(), maker()).fit(X, y)
    test = m.predict_proba(Xfull[n:])
    sc = [(f1_score(y, adj(oof, t), average='macro'), t) for t in np.arange(0, 1.01, 0.05)]
    f, t = max(sc)
    print(f'{name:22s} acc {accuracy_score(y,oof.argmax(1)):.3f} F1 {f:.4f} @tau {t:.2f}', flush=True)
    np.savez(W + 'fp_' + name + '.npz', oof=oof, test=test, tau=t, f1=f)

sets = {
    'r50_l3': r50['l3'],
    'r50_avg': r50['avg'],
    'r18_l3': r18['l3'],
    'r18_avg': r18['avg'],
    'r18_l3_r50_l3': np.hstack([r18['l3'], r50['l3']]),
    'r50_l3_flip': r50['l3_flip'],
    'r50_avg_flip': r50['avg_flip'],
    'r18_l3_flip': r18['l3_flip'],
    'r18_all_r50_all': np.hstack([r18['l3'], r18['avg'], r50['l3'], r50['avg']]),
}
for name, X in sets.items():
    run(name, X, lambda: LogisticRegression(C=0.03, max_iter=5000))
    run(name + '_norm', normalize(X), lambda: LogisticRegression(C=0.3, max_iter=5000))
