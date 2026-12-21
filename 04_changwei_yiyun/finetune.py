import sys, time, copy, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, '/Users/zhangminli/Library/CloudStorage/坚果云-youyangstrong@foxmail.com/博士学习/博一第一学期/大数据与人工智能/图像分类作业/work')
from util import *
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score

MODE = sys.argv[1] if len(sys.argv) > 1 else 'cv'
BETA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
ARCH = sys.argv[4] if len(sys.argv) > 4 else 'r18'
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0
SIZE = int(sys.argv[6]) if len(sys.argv) > 6 else 160
LRB = 2e-5; LRH = 2e-4
torch.manual_seed(SEED); np.random.seed(SEED)
set_threads(6)
tr, te, xtr, xte = get_data()
y = tr.label.values
n = len(tr)
cnt = np.bincount(y, minlength=10)
weights = torch.tensor((1.0 / np.maximum(cnt, 1)) ** BETA, dtype=torch.float32)
weights = weights / weights.mean()
prior = cnt / n
path = '/tmp/resnet18.pth' if ARCH == 'r18' else '/tmp/resnet50.pth'

def aug(x, strong=True):
    b = x.size(0)
    # pad + random crop
    x = F.pad(x, (4, 4, 4, 4), mode='reflect')
    crops = []
    for i in range(b):
        top = np.random.randint(0, 9); left = np.random.randint(0, 9)
        crops.append(x[i, :, top:top+32, left:left+32])
    x = torch.stack(crops)
    if np.random.rand() < 0.5:
        x = x.flip(-1)
    if strong:
        # color jitter
        for i in range(b):
            if np.random.rand() < 0.7:
                bf = 1 + (np.random.rand()-0.5)*0.3
                cf = 1 + (np.random.rand()-0.5)*0.3
                sf = 1 + (np.random.rand()-0.5)*0.3
                m = x[i].mean(dim=(1,2), keepdim=True)
                z = (x[i]-m)*cf + m
                z = z * torch.tensor([bf,sf,bf]).view(3,1,1)
                x[i] = z.clamp(0,1)
    return x

def make_model():
    net = build_net(ARCH, path, 10)
    return net

def train_one(xv, yv, epochs=EPOCHS, verbose=False):
    net = make_model()
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    opt = torch.optim.AdamW([
        {'params': [p for k, p in net.named_parameters() if not k.startswith('fc')], 'lr': LRB},
        {'params': net.fc.parameters(), 'lr': LRH}], weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=LRB*0.05)
    yt = torch.tensor(yv, dtype=torch.long)
    best = None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xv))
        losses = []
        for k in range(0, len(xv), 16):
            idx = perm[k:k+16]
            xx = to224(aug(xv[idx]), SIZE)
            opt.zero_grad(set_to_none=True)
            out = net(norm(xx))
            loss = crit(out, yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        if verbose:
            print(f'  ep{ep+1:2d} loss {np.mean(losses):.3f}', flush=True)
    return net

@torch.no_grad()
def predict(net, x, tta=True):
    net.eval()
    outs = []
    for k in range(0, len(x), 16):
        xx = to224(x[k:k+16], SIZE)
        zz = norm(xx)
        p = F.softmax(net(zz), -1)
        if tta:
            p = (p + F.softmax(net(zz.flip(-1)), -1)) / 2
        outs.append(p.cpu())
    return torch.cat(outs).numpy()

def adj(pred, tau):
    return (np.log(np.maximum(pred, 1e-12)) - tau * np.log(prior)).argmax(1)

def best_tau(yy, pp):
    return max([(f1_score(yy, adj(pp, t), average='macro'), t) for t in np.arange(-0.05, 0.76, 0.05)])

if MODE == 'cv':
    oof = np.zeros((n, 10))
    t0 = time.time()
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(xtr, y)):
        net = train_one(xtr[a], y[a])
        oof[b] = predict(net, xtr[b])
        sc, tau = best_tau(y[b], oof[b])
        print(f'fold{fold}: acc {accuracy_score(y[b],oof[b].argmax(1)):.3f} F1 {f1_score(y[b],oof[b].argmax(1),average="macro"):.3f} best {sc:.3f} tau {tau:.2f} ({time.time()-t0:.0f}s)', flush=True)
    np.save(W + f'oof_ft_{ARCH}_{SIZE}_{BETA}_{SEED}.npy', oof)
    sc, tau = best_tau(y, oof)
    print(f'OOF total: acc {accuracy_score(y,oof.argmax(1)):.3f} F1 {f1_score(y,oof.argmax(1),average="macro"):.4f} best {sc:.4f} tau {tau:.2f}')
elif MODE == 'full':
    net = train_one(xtr, y, verbose=True)
    pp = predict(net, xte)
    np.save(W + f'test_ft_{ARCH}_{SIZE}_{BETA}_{SEED}.npy', pp)
    print('saved test probs', pp.shape)
