#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
针刺深度预测 - 最终版本（线上 MAE 0.415301，达标 0.45）

任务：对测试集 200 帧单帧图片，预测针刺入皮肤的深度 XD（单位 mm）。
评分：MAE（平均绝对误差），目标 <= 0.45。

方法五步（详见说明文档）：
  1. 模板跟踪：用训练帧 train/28.jpg 的针柄区域做模板，对每一帧做 NCC 匹配，
     得到针柄位置 (x, y)。
  2. 主轴投影：把训练集针柄轨迹做 SVD，取主轴方向，把位置投影成标量 t
     （"针柄沿进针方向的位移"），同时保留竖直坐标 py。
  3. 保序映射：用训练数据 (t -> 深度) 做 PAVA 保序回归，得到单调映射表。
  4. 外推：测试帧的 t 超出训练范围时，用斜率 0.045（mm/像素）线性外推。
  5. 平滑：对最终预测做 Kalman 平滑（q1=0.4, q2=0.005, R=0.3），消除跟踪噪声。

依赖：numpy, pillow, scipy（均为常见科学计算库）。
用法：
  python3 predict_final.py <数据根目录> [--output 输出提交文件] [--loo]
其中 <数据根目录> 需包含 train/images/、test/images/、train/train.txt。
"""

import os
import sys
import argparse

import numpy as np
from PIL import Image
from scipy import signal


# ----------------------------------------------------------------------------
# 全局参数（全部来自最终调优结果，请勿随意修改）
# ----------------------------------------------------------------------------
TPL_SRC = "train/images/28.jpg"     # 模板来源：训练第 28 帧
TPL_BOX = (408, 498, 1128, 1200)    # 模板裁剪框 (y0, y1, x0, x1) = 针柄区域
SEARCH_BOX = (340, 1000, 360, 320)  # NCC 搜索窗 (y0, x0, h, w)
EXTRAP_SLOPE = 0.045                # 外推斜率（mm/像素）——关键调优参数
KALMAN_Q1, KALMAN_Q2, KALMAN_R = 0.4, 0.005, 0.3
CLIP_MIN, CLIP_MAX = 0.0, 37.0      # 深度物理范围（针总长 37mm）


# ----------------------------------------------------------------------------
# 图像与模板跟踪
# ----------------------------------------------------------------------------
def load_gray(path):
    """读取图片并转为灰度 float32。"""
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def ncc_map(img, tpl):
    """计算模板 tpl 在 img 上的归一化互相关（NCC）响应图。"""
    t = tpl - tpl.mean()
    tn = np.sqrt((t * t).sum()) + 1e-9
    num = signal.fftconvolve(img, t[::-1, ::-1], mode="valid")
    ones = np.ones(tpl.shape)
    n = tpl.size
    s = signal.fftconvolve(img, ones, mode="valid")
    s2 = signal.fftconvolve(img * img, ones, mode="valid")
    mean = s / n
    var = s2 / n - mean * mean
    return num / (np.sqrt(np.maximum(var, 0) * n) * tn + 1e-9)


def track_position(path, tpl, sy0, sx0):
    """在搜索窗内用 NCC 找针柄位置，返回 (x, y, ncc_score)。"""
    img = load_gray(path)
    patch = img[sy0:sy0 + 360, sx0:sx0 + 320]
    m = ncc_map(patch, tpl)
    iy, ix = np.unravel_index(np.argmax(m), m.shape)
    x = sx0 + ix + tpl.shape[1] / 2.0
    y = sy0 + iy + tpl.shape[0] / 2.0
    return x, y, float(m[iy, ix])


# ----------------------------------------------------------------------------
# 特征构建：SVD 主轴投影 t + 竖直坐标 py
# ----------------------------------------------------------------------------
def build_features(Ptr, Pte):
    """对训练轨迹做 SVD 得到主轴，把位置投影成 t；py 直接取 y 坐标。"""
    c0 = Ptr.mean(axis=0)
    Z = Ptr - c0
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    axis = Vt[0]
    if axis[1] < 0:
        axis = -axis
    ttr = (Ptr - c0) @ axis
    tte = (Pte - c0) @ axis
    return ttr, tte, Ptr[:, 1], Pte[:, 1]


# ----------------------------------------------------------------------------
# PAVA 保序映射 + 尾部线性外推
# ----------------------------------------------------------------------------
def pava_isotonic(x, y):
    """保序回归（PAVA）：合并相邻违反单调性的点，输出阶梯状单调映射。"""
    o = np.argsort(x)
    xs = x[o].astype(float)
    ys = y[o].astype(float)
    w = np.ones(len(xs))
    i = 0
    while i < len(ys) - 1:
        if ys[i] > ys[i + 1]:
            total = w[i] + w[i + 1]
            ys[i] = (ys[i] * w[i] + ys[i + 1] * w[i + 1]) / total
            xs[i] = (xs[i] + xs[i + 1]) / 2.0
            w[i] = total
            ys = np.delete(ys, i + 1)
            xs = np.delete(xs, i + 1)
            w = np.delete(w, i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    return xs, ys


def iso_predict(xq, xtr, ytr, slope):
    """在训练映射表上查值；超出训练范围时用固定斜率线性外推。"""
    bx, bv = pava_isotonic(xtr, ytr)
    q = np.atleast_1d(np.asarray(xq, float))
    out = np.interp(q, bx, bv).copy()
    up = q > bx[-1]
    lo = q < bx[0]
    out[up] = bv[-1] + (q[up] - bx[-1]) * slope
    out[lo] = bv[0] + (q[lo] - bx[0]) * slope
    return out


# ----------------------------------------------------------------------------
# Kalman 平滑（恒定速度模型）
# ----------------------------------------------------------------------------
def kalman_smooth(meas, q1, q2, R):
    """一维恒定速度 Kalman 滤波器：状态 = [深度, 深度变化率]。"""
    meas = np.asarray(meas, float)
    x = np.array([meas[0], 0.0])
    P = np.array([[10.0, 0.0], [0.0, 1.0]])
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.array([[q1, q1 / 2.0], [q1 / 2.0, q2]])
    out = np.zeros(len(meas))
    for t in range(len(meas)):
        x = F @ x
        P = F @ P @ F.T + Q
        S = float((H @ P @ H.T)[0, 0]) + R
        K = (P @ H.T) / S
        x = x + (K * (meas[t] - float((H @ x)[0]))).ravel()
        P = (np.eye(2) - K @ H) @ P
        out[t] = float(x[0])
    return out


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="针刺深度预测（最终版）")
    parser.add_argument("base", help="数据根目录（含 train/、test/、train/train.txt）")
    parser.add_argument("--output", default="sample_submission.txt",
                        help="输出提交文件路径（默认 sample_submission.txt）")
    parser.add_argument("--loo", action="store_true", help="额外输出训练留一法 LOO 误差")
    args = parser.parse_args()

    base = args.base
    # 训练真值
    with open(os.path.join(base, "train", "train.txt")) as f:
        y = np.array([float(l.split()[1]) for l in f if l.strip()])
    # 测试文件名顺序（按样例提交文件行序；若不存在则按 test/images 数字序）
    sample = os.path.join(base, "sample_submission.txt")
    if os.path.exists(sample):
        order = [l.split()[0] for l in open(sample) if l.strip()]
    else:
        order = [f"{i}.jpg" for i in range(300, 500)]

    # 1) 模板与跟踪
    print("[1/5] NCC 模板跟踪 ...")
    tpl = load_gray(os.path.join(base, TPL_SRC))[408:498, 1128:1200]
    Rtr = np.array([track_position(os.path.join(base, "train/images", f"{i}.jpg"),
                                   tpl, 340, 1000) for i in range(57)])
    Rte = np.array([track_position(os.path.join(base, "test/images", fn),
                                   tpl, 340, 1000) for fn in order])
    Ptr, Pte = Rtr[:, :2], Rte[:, :2]

    # 2) 特征
    print("[2/5] SVD 主轴投影 ...")
    ttr, tte, pyr_tr, pyr_te = build_features(Ptr, Pte)

    # 3) + 4) 映射与外推（t 和 py 各做一次，取平均）
    print("[3/5] PAVA 保序映射 + 外推（斜率 %.3f）..." % EXTRAP_SLOPE)
    pred_t = iso_predict(tte, ttr, y, EXTRAP_SLOPE)
    pred_py = iso_predict(pyr_te, pyr_tr, y, EXTRAP_SLOPE)
    ens = np.mean([pred_t, pred_py], axis=0)

    # 5) 平滑
    print("[4/5] Kalman 平滑 ...")
    final = np.clip(kalman_smooth(ens, KALMAN_Q1, KALMAN_Q2, KALMAN_R),
                    CLIP_MIN, CLIP_MAX)

    # 输出
    print("[5/5] 写出提交文件 ...")
    with open(args.output, "w") as f:
        for fn, v in zip(order, final):
            f.write(f"{fn} {v:.6f}\n")
    print(f"完成：{args.output}  共 {len(final)} 帧，"
          f"范围 {final.min():.2f}-{final.max():.2f}，均值 {final.mean():.2f}")

    # 可选：训练 LOO
    if args.loo:
        errs = []
        for i in range(57):
            keep = np.ones(57, bool)
            keep[i] = False
            pt = iso_predict(np.array([ttr[i]]), ttr[keep], y[keep], EXTRAP_SLOPE)[0]
            pp = iso_predict(np.array([pyr_tr[i]]), pyr_tr[keep], y[keep], EXTRAP_SLOPE)[0]
            errs.append(abs(0.5 * (pt + pp) - y[i]))
        print(f"训练留一法 LOO MAE = {np.mean(errs):.4f}（仅供参考，线上以测试为准）")


if __name__ == "__main__":
    main()
