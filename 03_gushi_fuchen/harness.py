import numpy as np, pandas as pd, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/zhangminli/Downloads/student_release/work')
from fe import build
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

REF=dict(mae=1.104245,mape=1.127963,ws=39.065748)
def score(mae,mape,picp,ws):
    if picp<90: return 0.0
    return 100*(REF['mae']/mae)**0.35*(REF['mape']/mape)**0.15*(min(picp,95)/95)**0.35*(REF['ws']/ws)**0.15
def metrics(m,L,U,pl,pu):
    mae=np.mean(np.abs(m-(pl+pu)/2))
    mape=np.mean(np.abs(m-(pl+pu)/2)/m)*100
    picp=np.mean((pl<=L)&(U<=pu))*100
    w=(pu-pl); wt=U-L
    ws=np.mean(2*np.abs(w-wt)/(w+wt+1e-12))*100
    return mae,mape,picp,ws

def load(path):
    df=pd.read_csv(path)
    X,c9,wmean,wlast,h,l,c=build(df)
    return df,X,c9,wmean,wlast,h,l,c

def ridge(alpha=30.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
