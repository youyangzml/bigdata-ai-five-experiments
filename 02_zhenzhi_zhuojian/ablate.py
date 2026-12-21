import numpy as np, os, sys, warnings
from PIL import Image
warnings.filterwarnings('ignore')
from predict_final import load_gray, ncc_map, track_position, pava_isotonic, iso_predict, kalman_smooth
from scipy import signal
import os, sys
base=sys.argv[1] if len(sys.argv)>1 else 'student_package'
y=np.array([float(l.split()[1]) for l in open(f'{base}/train/train.txt') if l.strip()])
tpl=load_gray(f'{base}/train/images/28.jpg')[408:498, 1128:1200]
R=np.array([track_position(f'{base}/train/images/{i}.jpg', tpl, 340, 1000) for i in range(57)])
P=R[:,:2]; ncc=R[:,2]
print('NCC min/mean', ncc.min().round(3), ncc.mean().round(3))
# v0: raw 32x32 pixel ridge LOO
from sklearn.linear_model import Ridge
X=[]
for i in range(57):
    im=Image.open(f'{base}/train/images/{i}.jpg').convert('L').resize((32,32))
    X.append(np.asarray(im,dtype=float).ravel()/255.)
X=np.array(X)
pred=np.zeros(57)
for i in range(57):
    m=Ridge(alpha=10).fit(np.delete(X,i,0),np.delete(y,i)); pred[i]=m.predict(X[i:i+1])[0]
print(f'v0 pixel-ridge LOO MAE {np.abs(pred-y).mean():.4f}')
# helper LOO for position-based models
def loo_pos(kind):
    e=[]
    for i in range(57):
        keep=np.ones(57,bool); keep[i]=False
        c0=P[keep].mean(0); Z=P[keep]-c0; _,_,Vt=np.linalg.svd(Z,full_matrices=False); axis=Vt[0]
        if axis[1]<0: axis=-axis
        ttr=(P[keep]-c0)@axis; tte=np.array([(P[i]-c0)@axis])
        if kind=='lin_xy':
            A=np.c_[P[keep],np.ones(keep.sum())]; pr=np.r_[P[i],1.0]@np.linalg.lstsq(A,y[keep],rcond=None)[0]
        elif kind=='lin_t':
            A=np.c_[ttr,np.ones(keep.sum())]; pr=np.r_[tte[0],1.0]@np.linalg.lstsq(A,y[keep],rcond=None)[0]
        elif kind=='pava_t':
            pr=iso_predict(tte,ttr,y[keep],0.045)[0]
        elif kind=='pava_xy':
            p1=iso_predict(tte,ttr,y[keep],0.045)[0]
            p2=iso_predict(np.array([P[i,1]]),P[keep,1],y[keep],0.045)[0]
            pr=0.5*(p1+p2)
        elif kind=='iso_t_noslope':
            pr=iso_predict(tte,ttr,y[keep],0.0)[0]
        e.append(abs(pr-y[i]))
    return np.mean(e)
for k in ['lin_xy','lin_t','pava_t','iso_t_noslope','pava_xy']:
    print(f'{k:18s} LOO MAE {loo_pos(k):.4f}')
# full-fit sequence predictions + kalman smoothing (train sequence)
c0=P.mean(0); Z=P-c0; _,_,Vt=np.linalg.svd(Z,full_matrices=False); axis=Vt[0]
if axis[1]<0: axis=-axis
t=(P-c0)@axis
p1=iso_predict(t,t,y,0.045); p2=iso_predict(P[:,1],P[:,1],y,0.045); ens=0.5*(p1+p2)
for q1,q2,Rr in [(0.4,0.005,0.3),(0.05,0.001,0.1),(1.0,0.01,1.0)]:
    sm=kalman_smooth(ens,q1,q2,Rr)
    print(f'fit ens MAE {np.abs(ens-y).mean():.4f} kalman({q1},{q2},{Rr}) {np.abs(sm-y).mean():.4f}')
# slope sensitivity for pava_xy LOO
for s in [0.0,0.02,0.045,0.08]:
    e=[]
    for i in range(57):
        keep=np.ones(57,bool); keep[i]=False
        c0=P[keep].mean(0); Z=P[keep]-c0; _,_,Vt=np.linalg.svd(Z,full_matrices=False); ax=Vt[0]; ax=ax if ax[1]>=0 else -ax
        ttr=(P[keep]-c0)@ax; tte=np.array([(P[i]-c0)@ax])
        e.append(abs(0.5*(iso_predict(tte,ttr,y[keep],s)[0]+iso_predict(np.array([P[i,1]]),P[keep,1],y[keep],s)[0])-y[i]))
    print(f'slope {s} LOO {np.mean(e):.4f}')
