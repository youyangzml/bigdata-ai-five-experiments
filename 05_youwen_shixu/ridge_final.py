import numpy as np, time
from sklearn.linear_model import Ridge
D='/Users/zhangminli/Downloads/student_release/work5/'
X=np.load(D+'train_x.npy'); Y=np.load(D+'train_y.npy'); XT=np.load(D+'test_x.npy')
def dec(v):
    out=np.empty_like(v); cur=v[:,0].copy(); out[:,0]=cur
    for t in range(1,v.shape[1]):
        sw=v[:,t]!=0; cur=np.where(sw,v[:,t],cur); out[:,t]=cur
    return out
def feat(X):
    M=dec(X[:,:,4]).astype(np.float32); v0,v1,v2,v3,_,v5=[X[...,k] for k in range(6)]
    B=np.concatenate([X,M[...,None],(v0**2)[...,None],(v0*v1)[...,None],(v0*M)[...,None],(v1*M)[...,None]],-1).astype(np.float32)
    taus=[1,2,4,8,16,32,64,1e9]
    cols=[]
    for tau in taus:
        if tau==1: E=B
        elif tau>=1e8: E=np.cumsum(B,axis=1)/np.arange(1,B.shape[1]+1,dtype=np.float32)[None,:,None]
        else:
            a=1/tau; E=np.empty_like(B); E[:,0]=B[:,0]
            for t in range(1,B.shape[1]): E[:,t]=(1-a)*E[:,t-1]+a*B[:,t]
        cols.append(E)
    return np.concatenate(cols,-1)
t0=time.time()
Ftr=feat(X); Fte=feat(XT)
print('feat done',Ftr.shape,time.time()-t0,flush=True)
pred=np.zeros((len(XT),96),np.float32)
for j in range(96):
    A=Ftr[:,72+j]; m=Ridge(alpha=0.3).fit(A,Y[:,j]); pred[:,j]=m.predict(Fte[:,72+j])
    if j%24==23: print('j',j+1,'t',time.time()-t0,flush=True)
np.save(D+'pred_ridge.npy',pred)
print('ridge done mean',pred.mean(),'std',pred.std(),'time',time.time()-t0)
