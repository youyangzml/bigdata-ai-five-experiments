import sys, numpy as np, itertools
sys.path.insert(0, '/Users/zhangminli/Library/CloudStorage/坚果云-youyangstrong@foxmail.com/博士学习/博一第一学期/大数据与人工智能/图像分类作业/work')
from util import W
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score

data = np.load(W + 'feat_r18_224.npz')
y = data['y']; n = int(data['ntr'])
prior = np.bincount(y) / len(y)

def get_prob(name, X, clf, folds=5, seed=0, cw=None):
    oof = np.zeros((len(y), 10))
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        m = make_pipeline(StandardScaler(), clf(cw)).fit(X[a], y[a])
        oof[b] = m.predict_proba(X[b])
    return oof

def pred_adj(p, tau):
    return (np.log(np.maximum(p, 1e-12)) - tau * np.log(prior)).argmax(1)

def report(name, oof):
    acc = accuracy_score(y, oof.argmax(1))
    base = f1_score(y, oof.argmax(1), average='macro')
    taus = np.arange(-0.05, 0.81, 0.05)
    sc = [(f1_score(y, pred_adj(oof, t), average='macro'), t) for t in taus]
    best = max(sc)
    print(f'{name:30s} acc {acc:.3f} F1 {base:.4f} -> best {best[0]:.4f} @tau {best[1]:.2f}', flush=True)
    return best

sets = {
    'avg_flip': data['avg_flip'][:n],
    'l3_flip': data['l3_flip'][:n],
    'avg+l3': np.hstack([normalize(data['avg_flip'][:n]), normalize(data['l3_flip'][:n])]),
}
results = {}
for sname, X in sets.items():
    for C in [0.1, 1, 10, 100]:
        for cw in [None, 'balanced']:
            name = f'{sname} LR C={C} cw={cw}'
            oof = get_prob(name, X, lambda cw=cw: LogisticRegression(C=C, class_weight=cw, max_iter=3000), cw=cw)
            results[name] = report(name, oof)
        break
print('\nTop:', sorted(results.items(), key=lambda kv: -kv[1][0])[:8])
