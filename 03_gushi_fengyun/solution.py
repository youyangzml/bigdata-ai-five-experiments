# -*- coding: utf-8 -*-
"""
股票日线区间预测：用 9 个交易日 OHLC 预测第 10 日 low/high
================================================================
核心恒等式:  覆盖 [L,U] 的充要条件是  ŵ >= w + 2|c - m|
   -> 中心 c 用鞅估计(管 MAE/MAPE)，宽度 ŵ 用「所需宽度的条件 95% 分位」(管 PICP/WSMAPE)
评估: 训练域 OOF + 测试域重要性加权 OOF(权重由 train/test 判别器给出)
运行: python work/solution.py
"""
import numpy as np, pandas as pd, json
from sklearn.linear_model import QuantileRegressor, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

D = '/Users/zhangminli/Downloads/student_release/'
REF = dict(mae=1.104245, mape=1.127963, ws=39.065748)   # PPT 给定 LAST 基线

# ---------------------------------------------------------------- 特征
def features(df):
    h = np.column_stack([df[f'day{i}_high'] for i in range(1, 10)])
    l = np.column_stack([df[f'day{i}_low']  for i in range(1, 10)])
    c = np.column_stack([df[f'day{i}_close'] for i in range(1, 10)])
    c9 = c[:, -1]
    w  = (h - l) / c9[:, None]            # 各日相对振幅
    wm = w.mean(axis=1)                    # 9 日平均振幅 = 波动率状态
    rl = w[:, -1] / wm                     # 末日振幅扩张倍数
    return pd.DataFrame({'const': 1.0, 'wm': wm * 100, 'r_last': rl}), c9

def metrics(m, L, U, pl, pu, wt=None):
    wt = np.ones(len(m)) if wt is None else wt
    mae  = np.average(np.abs(m - (pl + pu) / 2), weights=wt)
    mape = np.average(np.abs(m - (pl + pu) / 2) / m, weights=wt) * 100
    picp = np.average((pl <= L) & (U <= pu), weights=wt) * 100
    ww, wt_ = pu - pl, U - L
    ws   = np.average(2 * np.abs(ww - wt_) / (ww + wt_ + 1e-12), weights=wt) * 100
    return mae, mape, picp, ws

def score(mae, mape, picp, ws):
    if picp < 90: return 0.0
    return 100 * (REF['mae']/mae)**0.35 * (REF['mape']/mape)**0.15 \
               * (min(picp, 95)/95)**0.35 * (REF['ws']/ws)**0.15

# ---------------------------------------------------------------- 数据
tr = pd.read_csv(D+'train.csv'); te = pd.read_csv(D+'test.csv')
Ftr, c9tr = features(tr); Fte, c9te = features(te)
m, L, U = tr.target_midpoint.values, tr.target_low.values, tr.target_high.values

# 1) 中心: 鞅 + 中位偏置  (46 个特征 / GBDT / Ridge 均无法击败它)
bias = np.median(m / c9tr - 1)
ctr_tr, ctr_te = c9tr * (1 + bias), c9te * (1 + bias)

# 2) 标签: 覆盖所需宽度 n = 2*max(c-L, U-c)，以 c9 归一化(%)
COLS = ['const', 'wm', 'r_last']
nreq = 2 * np.maximum(ctr_tr - L, U - ctr_tr) / c9tr * 100

def fit_shape(a, y, tau=0.95):
    q = QuantileRegressor(quantile=tau, alpha=0.0, solver='highs')
    q.fit(a[COLS].values, y); return q
def predict(q, b):
    return np.maximum(q.predict(b[COLS].values), 0.4)

# 3) OOF 形状预测 (5x10 折)
def oof_shape(seeds=range(5), folds=10):
    acc = np.zeros(len(Ftr))
    for s in seeds:
        kf = KFold(folds, shuffle=True, random_state=s)
        for a, b in kf.split(Ftr):
            acc[b] += predict(fit_shape(Ftr.iloc[a], nreq[a]), Ftr.iloc[b])
    return acc / len(list(seeds))
shape = oof_shape()

# 4) 覆盖率校准 k
def calib(shape, target, wt=None):
    lo, hi = 0.4, 2.2
    for _ in range(70):
        k = (lo + hi) / 2; w = shape * k / 100 * ctr_tr
        if metrics(m, L, U, ctr_tr - w/2, ctr_tr + w/2, wt)[2] < target: lo = k
        else: hi = k
    w = shape * k / 100 * ctr_tr
    return k, metrics(m, L, U, ctr_tr - w/2, ctr_tr + w/2, wt)

# 5) 测试域重要性加权 (train/test 判别器密度比)
Zall = np.column_stack([np.log(np.r_[c9tr, c9te]),
                        np.log(np.r_[Ftr.wm.values, Fte.wm.values]),
                        np.r_[Ftr.r_last.values, Fte.r_last.values]])
lab = np.r_[np.zeros(len(Ftr)), np.ones(len(Fte))]
scz = StandardScaler().fit(Zall)
clf = LogisticRegression(C=1.0, max_iter=3000).fit(scz.transform(Zall), lab)
p_tr = clf.predict_proba(scz.transform(Zall[:len(Ftr)]))[:, 1]
W = (p_tr / (1 - p_tr)) * (len(Fte) / len(Ftr)); W /= W.mean()

TARGET = 94.0
K, mt_tr = calib(shape, TARGET)
W_ = shape * K / 100 * ctr_tr
mt_wt = metrics(m, L, U, ctr_tr - W_/2, ctr_tr + W_/2, W)

print('偏置 = %+.4f%%   k = %.4f (目标训练域 PICP %.0f%%)' % (bias*100, K, TARGET))
print('\n【五项指标】')
print('%-18s %8s %9s %8s %10s %7s' % ('评估口径','MAE','MAPE%','PICP%','WSMAPE%','Score'))
print('%-18s %8.4f %9.4f %8.2f %10.2f %7.2f' % ('训练域 OOF', *mt_tr, score(*mt_tr)))
print('%-18s %8.4f %9.4f %8.2f %10.2f %7.2f' % ('测试域加权 OOF', *mt_wt, score(*mt_wt)))

# LAST 基线（第9日区间）在两个口径下的表现 -> 用于核对 PPT 的 ref
l9, h9 = tr.day9_low.values, tr.day9_high.values
mt_l, mt_lw = metrics(m,L,U,l9,h9), metrics(m,L,U,l9,h9,W)
print('%-18s %8.4f %9.4f %8.2f %10.2f %7.2f' % ('LAST 训练域', *mt_l, score(*mt_l)))
print('%-18s %8.4f %9.4f %8.2f %10.2f %7.2f' % ('LAST 测试域加权', *mt_lw, score(*mt_lw)))
print('%-18s %8.4f %9.4f %8s %10.4f %7s' % ('PPT 给定 ref', REF['mae'], REF['mape'], '-', REF['ws'], '-'))

# 6) 分层覆盖率
q = pd.qcut(Ftr.wm, 5, labels=False)
print('\n分层 PICP (训练域, 按 9 日均振幅五分位):')
for b in range(5):
    s = q == b
    pb = np.mean((ctr_tr[s]-W_[s]/2 <= L[s]) & (U[s] <= ctr_tr[s]+W_[s]/2)) * 100
    print('  Q%d wm=%4.2f%% n=%3d PICP %5.1f%%  宽度 %5.2f%%' %
          (b+1, Ftr.wm[s].mean(), s.sum(), pb, np.mean(W_[s]/c9tr[s]*100)))

# 7) 全量拟合 + 预测
qfull = fit_shape(Ftr, nreq)
w_te = predict(qfull, Fte) * K / 100 * ctr_te
pl, ph = ctr_te - w_te/2, ctr_te + w_te/2
sub = pd.DataFrame({'sample_id': te.sample_id, 'pred_low': pl, 'pred_high': ph})
sub.to_csv(D+'sample_submission.csv', index=False, float_format='%.6f')
json.dump({'bias_pct': float(bias*100), 'k': float(K), 'tau': 0.95,
           'width_coef': dict(zip(COLS, qfull.coef_.tolist())), 'width_intercept': float(qfull.intercept_),
           'oof_train': dict(zip(['mae','mape','picp','wsmape','score'], map(float, (*mt_tr, score(*mt_tr))))),
           'oof_testweighted': dict(zip(['mae','mape','picp','wsmape','score'], map(float, (*mt_wt, score(*mt_wt)))))},
          open(D+'work/model_params.json', 'w'), indent=2)
print('\n提交: %s  平均宽度 %.2f%%(test) / %.2f%%(train)' %
      (sub.shape, np.mean(w_te/c9te*100), np.mean(W_/c9tr*100)))
