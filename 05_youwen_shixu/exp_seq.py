import numpy as np, torch, torch.nn as nn, time, sys, os, json
torch.set_num_threads(6)
D='/Users/zhangminli/Downloads/student_release/work5/'
X=np.load(D+'train_x.npy'); Y=np.load(D+'train_y.npy'); XT=np.load(D+'test_x.npy')
def decode(v):
    out=np.empty_like(v); cur=v[:,0].copy(); out[:,0]=cur
    for t in range(1,v.shape[1]):
        sw=v[:,t]!=0; cur=np.where(sw,v[:,t],cur); out[:,t]=cur
    return out
def featurize(X):
    M=decode(X[:,:,4])
    return np.concatenate([X, M[:,:,None]],axis=2).astype(np.float32)
F=featurize(X); FT=featurize(XT)
ym=float(Y.mean()); ys=float(Y.std())
dev=torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
print('device', dev)

class NetStep(nn.Module):
    def __init__(self, din=7, h=96, layers=2, head_h=64, dropout=0.0):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(din,64), nn.GELU())
        self.gru=nn.GRU(64,h,num_layers=layers,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.Linear(2*h,head_h), nn.GELU(), nn.Linear(head_h,1))
    def forward(self,x):
        z=self.inp(x); o,_=self.gru(z)
        fut=o[:,72:,:]
        return self.head(fut).squeeze(-1)

class NetCat(nn.Module):
    def __init__(self, din=7, h=96, layers=2, head_h=64):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(din,64), nn.GELU())
        self.gru=nn.GRU(64,h,num_layers=layers,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.Linear(2*h+din,head_h), nn.GELU(), nn.Linear(head_h,1))
    def forward(self,x):
        z=self.inp(x); o,_=self.gru(z)
        fut=torch.cat([o[:,72:,:], x[:,72:,:]],dim=-1)
        return self.head(fut).squeeze(-1)

class NetDec(nn.Module):
    """BiGRU encoder over 168 -> context; GRU decoder over future 96 drivers."""
    def __init__(self, din=7, h=96, layers=2, dh=128):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(din,64), nn.GELU())
        self.enc=nn.GRU(64,h,num_layers=layers,batch_first=True,bidirectional=True)
        self.dec=nn.GRU(din,dh,num_layers=1,batch_first=True)
        self.ctx=nn.Linear(2*h,dh)
        self.head=nn.Sequential(nn.Linear(dh+din,dh//2), nn.GELU(), nn.Linear(dh//2,1))
    def forward(self,x):
        z=self.inp(x); o,_=self.enc(z)
        ctx=self.ctx(o[:,71,:])
        h0=ctx.unsqueeze(0)
        xf=x[:,72:,:]
        d,_=self.dec(xf,h0)
        # output at each step
        return self.head(torch.cat([d,xf],dim=-1)).squeeze(-1)

def evaluate(net, fv, yv):
    net.eval(); ps=[]
    with torch.no_grad():
        for i in range(0,len(fv),512):
            ps.append(net(fv[i:i+512].to(dev)).cpu().numpy())
    p=np.concatenate(ps)*ys+ym
    return np.abs(p-yv).mean(), p

def main(kind='step', epochs=12, bs=256, lr=2.5e-3, h=96, seed=0, train_n=12000, evals=1):
    torch.manual_seed(seed); np.random.seed(seed)
    n=len(F); tr_idx=np.arange(train_n); va_idx=np.arange(train_n,n)
    ft=torch.tensor(F[tr_idx],device=dev); yt=torch.tensor((Y[tr_idx]-ym)/ys,device=dev)
    fv=torch.tensor(F[va_idx]); yv=Y[va_idx]
    net={'step':NetStep,'cat':NetCat,'dec':NetDec}[kind](h=h).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    lossfn=nn.L1Loss(); t0=time.time()
    best=9e9
    for ep in range(epochs):
        net.train(); perm=torch.randperm(len(tr_idx),device=dev); tl=0
        for i in range(0,len(perm),bs):
            idx=perm[i:i+bs]; opt.zero_grad()
            l=lossfn(net(ft[idx]),yt[idx]); l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.0); opt.step()
            tl+=l.item()*len(idx)
        sched.step()
        if ep%evals==evals-1 or ep==epochs-1:
            vmae,_=evaluate(net,fv,yv)
            best=min(best,vmae)
            print(f'[{kind} h{h} s{seed}] ep {ep+1}/{epochs} train {tl/len(perm)*ys:.4f} val {vmae:.4f} best {best:.4f} lr {sched.get_last_lr()[0]:.5f} {time.time()-t0:.0f}s',flush=True)
    return best

if __name__=='__main__':
    kind=sys.argv[1] if len(sys.argv)>1 else 'step'
    ep=int(sys.argv[2]) if len(sys.argv)>2 else 12
    h=int(sys.argv[3]) if len(sys.argv)>3 else 96
    seed=int(sys.argv[4]) if len(sys.argv)>4 else 0
    main(kind, ep, h=h, seed=seed)
