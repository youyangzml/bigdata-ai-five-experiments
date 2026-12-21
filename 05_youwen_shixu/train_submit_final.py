import numpy as np, torch, torch.nn as nn, time, sys, os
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

class NetStep(nn.Module):
    def __init__(self, din=7, h=96, layers=2, head_h=64):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(din,64), nn.GELU())
        self.gru=nn.GRU(64,h,num_layers=layers,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.Linear(2*h,head_h), nn.GELU(), nn.Linear(head_h,1))
    def forward(self,x):
        z=self.inp(x); o,_=self.gru(z)
        return self.head(o[:,72:,:]).squeeze(-1)

class NetCat(nn.Module):
    def __init__(self, din=7, h=96, layers=2, head_h=64):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(din,64), nn.GELU())
        self.gru=nn.GRU(64,h,num_layers=layers,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.Linear(2*h+din,head_h), nn.GELU(), nn.Linear(head_h,1))
    def forward(self,x):
        z=self.inp(x); o,_=self.gru(z)
        return self.head(torch.cat([o[:,72:,:], x[:,72:,:]],dim=-1)).squeeze(-1)

class NetDec(nn.Module):
    def __init__(self, din=7, h=96, layers=2, dh=128):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(din,64), nn.GELU())
        self.enc=nn.GRU(64,h,num_layers=layers,batch_first=True,bidirectional=True)
        self.ctx=nn.Linear(2*h,dh)
        self.dec=nn.GRU(din,dh,num_layers=1,batch_first=True)
        self.head=nn.Sequential(nn.Linear(dh+din,dh//2), nn.GELU(), nn.Linear(dh//2,1))
    def forward(self,x):
        z=self.inp(x); o,_=self.enc(z)
        h0=self.ctx(o[:,71,:]).unsqueeze(0)
        xf=x[:,72:,:]
        d,_=self.dec(xf,h0)
        return self.head(torch.cat([d,xf],dim=-1)).squeeze(-1)

def train_one(kind, epochs, seed, bs=192, lr=2.5e-3, h=96):
    torch.manual_seed(seed); np.random.seed(seed)
    ft=torch.tensor(F,device=dev); yt=torch.tensor((Y-ym)/ys,device=dev); fte=torch.tensor(FT,device=dev)
    cls={'step':NetStep,'cat':NetCat,'dec':NetDec}[kind]
    net=cls(h=h).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    lossfn=nn.L1Loss(); n=len(F); t0=time.time()
    for ep in range(epochs):
        net.train(); perm=torch.randperm(n,device=dev); tl=0
        for i in range(0,n,bs):
            idx=perm[i:i+bs]; opt.zero_grad()
            l=lossfn(net(ft[idx]),yt[idx]); l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.0); opt.step()
            tl+=l.item()*len(idx)
        sched.step()
        print(f'[final {kind} s{seed}] ep {ep+1}/{epochs} trainMAE {tl/n*ys:.4f} lr {sched.get_last_lr()[0]:.5f} {time.time()-t0:.0f}s',flush=True)
    net.eval(); ps=[]
    with torch.no_grad():
        for i in range(0,len(fte),512):
            ps.append(net(fte[i:i+512]).cpu().numpy())
    p=np.concatenate(ps)*ys+ym
    np.save(D+f'pred_sub_{kind}_s{seed}.npy',p)
    torch.save(net.state_dict(),D+f'net_sub_{kind}_s{seed}.pt')
    print(f'[final {kind} s{seed}] done test mean {p.mean():.3f} std {p.std():.3f} min {p.min():.2f} max {p.max():.2f}',flush=True)
    return p

if __name__=='__main__':
    kind=sys.argv[1] if len(sys.argv)>1 else 'step'
    epochs=int(sys.argv[2]) if len(sys.argv)>2 else 24
    seeds=[int(s) for s in (sys.argv[3] if len(sys.argv)>3 else '0').split(',')]
    ps=[]
    for s in seeds:
        ps.append(train_one(kind,epochs,s))
    ens=np.mean(ps,axis=0)
    np.save(D+f'pred_sub_{kind}_ens.npy',ens)
    print('ens', ens.shape, ens.mean(), ens.std(), ens.min(), ens.max())
