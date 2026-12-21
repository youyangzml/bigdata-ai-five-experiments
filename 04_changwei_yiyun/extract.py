import sys, time, numpy as np, torch
sys.path.insert(0, '/Users/zhangminli/Library/CloudStorage/坚果云-youyangstrong@foxmail.com/博士学习/博一第一学期/大数据与人工智能/图像分类作业/work')
from util import *

arch = sys.argv[1] if len(sys.argv) > 1 else 'r18'
size = int(sys.argv[2]) if len(sys.argv) > 2 else 224
batch = int(sys.argv[3]) if len(sys.argv) > 3 else 16
path = '/tmp/resnet18.pth' if arch == 'r18' else '/tmp/resnet50.pth'
set_threads(6)
tr, te, xtr, xte = get_data()
x = torch.cat([xtr, xte])
net = build_net(arch, path, 1000).eval()

feat3 = {}
h = net.layer3.register_forward_hook(lambda m, i, o: feat3.__setitem__('v', F.adaptive_avg_pool2d(o, (1, 1)).flatten(1).detach()))

def run(flip=False):
    outs, o3 = [], []
    t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(x), batch):
            xx = to224(x[k:k+batch], size)
            if flip:
                xx = xx.flip(-1)
            z = norm(xx)
            _, f = net(z, return_feat=True)
            outs.append(f.cpu())
            o3.append(feat3['v'].cpu())
            if k % (batch*10) == 0:
                print(f'{"flip" if flip else "norm"} {k}/{len(x)} {time.time()-t0:.1f}s', flush=True)
    return torch.cat(outs).numpy(), torch.cat(o3).numpy()

f1, l3 = run(False)
F1, L3 = run(True)
np.savez(W + f'feat_{arch}_{size}.npz', avg=f1, avg_flip=(f1+F1)/2, l3=l3, l3_flip=(l3+L3)/2,
         y=tr.label.values, ntr=len(tr))
print('saved', f1.shape, l3.shape)
