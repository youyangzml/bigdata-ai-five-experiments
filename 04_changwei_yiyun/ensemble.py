import sys, glob, os, numpy as np, pandas as pd
sys.path.insert(0, '/Users/zhangminli/Library/CloudStorage/坚果云-youyangstrong@foxmail.com/博士学习/博一第一学期/大数据与人工智能/图像分类作业/work')
from util import W, P
from sklearn.metrics import f1_score, accuracy_score

r18 = np.load(W + 'feat_r18_224.npz')
y = r18['y']; n = len(y)
prior = np.bincount(y) / n
logp = np.log(prior)

def adj(p, tau):
    return (np.log(np.maximum(p, 1e-12)) - tau * logp).argmax(1)

def pred_mult(p, mult):
    return (np.log(np.maximum(p, 1e-12)) + mult).argmax(1)

def best_tau(p, yy=y):
    vals = [(f1_score(yy, adj(p, t), average='macro'), t) for t in np.arange(-0.1, 1.01, 0.05)]
    return max(vals)

def fitted_mult(p, yy, idx, lam=1.0):
    """coordinate search of per-class log multipliers on idx"""
    m = np.zeros(10)
    base = pred_mult(p[idx], m)
    score = f1_score(yy[idx], base, average='macro')
    for it in range(4):
        improved = False
        for c in range(10):
            best = (score, m[c])
            for v in np.arange(-0.8, 0.81, 0.1):
                mm = m.copy(); mm[c] = v
                s = f1_score(yy[idx], pred_mult(p[idx], mm), average='macro')
                if s > best[0] + 1e-5:
                    best = (s, v)
            if best[0] > score + 1e-5:
                score, m[c] = best
                improved = True
        if not improved:
            break
    return m * lam, score

# ---------- load components ----------
oof, test = {}, {}
for f in sorted(glob.glob(W + 'fp_*.npz')):
    name = os.path.basename(f)[3:-4]
    z = np.load(f)
    oof[name] = z['oof']; test[name] = z['test']
for f in sorted(glob.glob(W + 'oof_ft_*.npy')):
    name = 'ft_' + os.path.basename(f)[7:-4]
    oof[name] = np.load(f)
    tf = W + 'test_ft_' + os.path.basename(f)[7:]
    if os.path.exists(tf):
        test[name] = np.load(tf)
print('components:', sorted(oof.keys()))

# ---------- single models ----------
for name in sorted(oof):
    if name not in test: continue
    sc, tau = best_tau(oof[name])
    print(f'{name:28s} F1 {sc:.4f} tau {tau:.2f}')

# ---------- simple average of top components ----------
cand = [k for k in oof if k in test]
tops = sorted(cand, key=lambda k: -best_tau(oof[k])[0])[:6]
print('\nTop:', [(k, round(best_tau(oof[k])[0], 4)) for k in tops])
results = []
for r in range(2, len(tops)+1):
    for subset in __import__('itertools').combinations(tops, r):
        p = np.mean([oof[k] for k in subset], 0)
        sc, tau = best_tau(p)
        results.append((sc, subset, tau))
results.sort(reverse=True)
for sc, subset, tau in results[:8]:
    print(f'avg {str(subset):70s} F1 {sc:.4f} tau {tau:.2f}')

# ---------- weighted search top-3 ----------
best = (-1, None)
for w1 in np.arange(0, 1.01, 0.1):
    for w2 in np.arange(0, 1.01-w1, 0.1):
        w3 = 1-w1-w2
        if w3 < -1e-9: continue
        a, b, c = tops[:3]
        p = w1*oof[a] + w2*oof[b] + w3*oof[c]
        sc, tau = best_tau(p)
        if sc > best[0]: best = (sc, (w1,w2,w3), tau)
print('\nweighted top3:', best)

# ---------- per-class multiplier (cross-fitted check) ----------
sc, subset, tau = results[0]
p = np.mean([oof[k] for k in subset], 0)
rng = np.random.default_rng(0); perm = rng.permutation(n)
h1, h2 = perm[:n//2], perm[n//2:]
m1, s1 = fitted_mult(p, y, h1)
m2, s2 = fitted_mult(p, y, h2)
base1 = f1_score(y[h1], adj(p[h1], tau), average='macro')
base2 = f1_score(y[h2], adj(p[h2], tau), average='macro')
print(f'\nmultiplier crossfit: base {base1:.4f}/{base2:.4f} fitted {s1:.4f}/{s2:.4f} corr {np.corrcoef(m1,m2)[0,1]:.3f}')
print('  m1',np.round(m1,2),'\n  m2',np.round(m2,2))

if len(sys.argv) > 1 and sys.argv[1] == 'submit':
    sub = pd.read_csv(P + 'sample_submission.csv')
    pp = np.mean([test[k] for k in subset], 0)
    pred = adj(pp, tau)
    sub['label'] = pred
    sub.to_csv(P + 'sample_submission.csv', index=False)
    print('\nsubmission written', sub.shape, 'pred counts', np.bincount(pred, minlength=10))
