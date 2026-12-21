import numpy as np, pandas as pd
from PIL import Image
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D='/Users/zhangminli/Library/CloudStorage/坚果云-youyangstrong@foxmail.com/博士学习/博一第一学期/大数据与人工智能/图像分类作业/student_package/'
tr=pd.read_csv(D+'train.csv'); te=pd.read_csv(D+'sample_submission.csv')

def feat(path):
    im=Image.open(path).convert('RGB')
    a=np.asarray(im,dtype=np.float32)/255.
    f=[]
    for c in range(3):
        ch=a[:,:,c]
        f += [ch.mean(),ch.std()]
        for g in range(4):
            for h in range(4):
                f.append(ch[g*8:(g+1)*8,h*8:(h+1)*8].mean())
    gray=a.mean(axis=2)
    gx=np.diff(gray,axis=1,prepend=gray[:,:1]); gy=np.diff(gray,axis=0,prepend=gray[:1,:])
    mag=np.hypot(gx,gy); ang=(np.arctan2(gy,gx)+np.pi)/np.pi*8 % 8
    for g in range(2):
        for h in range(2):
            m=mag[g*16:(g+1)*16,h*16:(h+1)*16].ravel()
            b=ang[g*16:(g+1)*16,h*16:(h+1)*16].ravel().astype(int)%8
            hist=np.bincount(b,weights=m,minlength=8); f+= list(hist/(hist.sum()+1e-6))
    return np.array(f)

Xtr=np.stack([feat(D+'train/'+i+'.png') for i in tr.image_id])
Xte=np.stack([feat(D+'test/'+i+'.png') for i in te.image_id])
y=tr.label.values
print('features', Xtr.shape)
skf=StratifiedKFold(5,shuffle=True,random_state=0)
for C in [1,10,100]:
    oof=np.zeros(len(y),int)
    for a,b in skf.split(Xtr,y):
        m=make_pipeline(StandardScaler(),SVC(C=C,gamma='scale',class_weight='balanced')).fit(Xtr[a],y[a])
        oof[b]=m.predict(Xtr[b])
    print(f'SVM C={C}: acc {accuracy_score(y,oof):.3f} macroF1 {f1_score(y,oof,average="macro"):.4f}')
np.save(D+'work/hand_Xtr.npy',Xtr); np.save(D+'work/hand_Xte.npy',Xte)
