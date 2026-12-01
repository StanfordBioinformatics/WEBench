# WHY: Search only weight quantization structure for evidence of a scaled float32 target head.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=140)
Z=np.load('/work/heads.npz'); B=Z['B']; D2=Z['D2']
def score(X):
    F=X.astype(np.float32)
    spacing=np.abs(np.spacing(F)).astype(np.float64)
    error=np.abs(X-F.astype(np.float64))/np.maximum(spacing,1e-30)
    return np.mean(error,axis=(-2,-1)),np.quantile(error,.9,axis=(-2,-1))
scales=np.unique(np.r_[np.arange(.05,3.001,.0025),[.8,1.,1.25,1.6,1.78,1.87]])
for j in [0,1,2,3,4,5,8]:
    d=D2[j].copy()
    if j==5: d[10,-1]-=.675
    vals=[]
    for start in range(0,len(scales),100):
        s=scales[start:start+100]
        X=B[None,:,:]+d[None,:,:]/s[:,None,None]
        vals.extend(score(X)[0])
    vals=np.array(vals); best=np.argsort(vals)[:8]
    print('candidate',j, 'best (scale, mean float32 fraction):',
          list(zip(scales[best],vals[best])))
    print('at unit scale',score(B+d))
