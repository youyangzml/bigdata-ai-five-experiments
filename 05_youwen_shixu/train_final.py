import numpy as np, torch, torch.nn as nn, time, sys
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

class Net(nn.Module):
    def __init__(self, din=7, h=96, layers=2, out=96):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(din,64), nn.GELU())
        self.gru=nn.GRU(64,h,num_layers=layers,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.Linear(8*h,256), nn.GELU(), nn.Linear(256,out))
    def forward(self,x):
        z=self.inp(x); o,_=self.gru(z)
        p=torch.cat([o[:,-1], o[:,0], o.mean(1), o.max(1).values],dim=1)
        return self.head(p)

def main(epochs=26,bs=192,lr=2.5e-3,seed=0,tag='gru'):
    torch.manual_seed(seed); np.random.seed(seed)
    ft=torch.tensor(F,device=dev); yt=torch.tensor((Y-ym)/ys,device=dev)
    ftest=torch.tensor(FT,device=dev)
    net=Net().to(dev)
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
        print(f'[{tag}] ep {ep} trainMAE {tl/n*ys:.4f} lr {sched.get_last_lr()[0]:.5f} t {time.time()-t0:.0f}s',flush=True)
        if ep%5==4 or ep==epochs-1:
            torch.save(net.state_dict(),D+f'{tag}.pt')
            net.eval()
            with torch.no_grad():
                pt=[]
                for i in range(0,len(ftest),256): pt.append(net(ftest[i:i+256]).cpu().numpy())
                pt=np.concatenate(pt)*ys+ym
            np.save(D+f'pred_{tag}.npy',pt)
            print(f'[{tag}] saved preds, test mean {pt.mean():.3f} std {pt.std():.3f}',flush=True)
if __name__=='__main__':
    main(epochs=int(sys.argv[1]) if len(sys.argv)>1 else 26, seed=int(sys.argv[2]) if len(sys.argv)>2 else 0, tag=sys.argv[3] if len(sys.argv)>3 else 'gru')
