import numpy as np, torch, torch.nn as nn, time, sys, os
torch.set_num_threads(6)
D='/Users/zhangminli/Downloads/student_release/work5/'
X=np.load(D+'train_x.npy'); Y=np.load(D+'train_y.npy')

def decode(v):
    # v: (B,T)
    B,T=v.shape
    out=np.empty_like(v); cur=v[:,0].copy(); out[:,0]=cur
    for t in range(1,T):
        sw=v[:,t]!=0; cur=np.where(sw,v[:,t],cur); out[:,t]=cur
    return out

def featurize(X):
    M=decode(X[:,:,4])
    F=np.concatenate([X, M[:,:,None]],axis=2).astype(np.float32)
    return F
F=featurize(X)
ym=Y.mean(); ys=Y.std()
N=len(F); ntr=12000
dev=torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
print('device',dev, flush=True)
ftr=torch.tensor(F[:ntr],device=dev); ytr=torch.tensor((Y[:ntr]-ym)/ys,device=dev)
fva=torch.tensor(F[ntr:],device=dev); yva=torch.tensor(Y[ntr:],device=dev)

class Net(nn.Module):
    def __init__(self, din=7, h=96, layers=2, out=96, drop=0.0):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(din,64), nn.GELU())
        self.gru=nn.GRU(64,h,num_layers=layers,batch_first=True,bidirectional=True,dropout=drop)
        self.head=nn.Sequential(nn.Linear(8*h,256), nn.GELU(), nn.Linear(256,out))
    def forward(self,x):
        z=self.inp(x)
        o,_=self.gru(z)            # B,T,2h
        # pool: last, first, mean, max
        p=torch.cat([o[:,-1], o[:,0], o.mean(1), o.max(1).values],dim=1)
        return self.head(p)

def run(h=96,layers=2,epochs=30,lr=2e-3,bs=128,loss='l1',seed=0,drop=0.0, wd=1e-5):
    torch.manual_seed(seed); np.random.seed(seed)
    net=Net(h=h,layers=layers,drop=drop).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    lossfn=nn.L1Loss() if loss=='l1' else nn.MSELoss()
    best=9
    for ep in range(epochs):
        net.train(); perm=torch.randperm(ntr,device=dev)
        tl=0
        for i in range(0,ntr,bs):
            idx=perm[i:i+bs]
            opt.zero_grad()
            out=net(ftr[idx])
            l=lossfn(out,ytr[idx])
            l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),2.0)
            opt.step(); tl+=l.item()*len(idx)
        sched.step()
        net.eval()
        with torch.no_grad():
            pv=torch.empty(len(fva),96,device=dev)
            for i in range(0,len(fva),256): pv[i:i+256]=net(fva[i:i+256])
            mae=(pv*ys+ym-yva).abs().mean().item()
        best=min(best,mae)
        if ep%2==0 or ep==epochs-1: print(f'ep {ep} train {tl/ntr:.4f} valMAE {mae:.4f} best {best:.4f} t {time.time()-T0:.0f}s',flush=True)
    return best,net

T0=time.time()
if __name__=='__main__':
    run(epochs=int(sys.argv[1]) if len(sys.argv)>1 else 20)
