# WHY: Fit mechanistic models to weight row means to estimate a shared fine-tune displacement.
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import skew
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; b=z["fc1_b"]
r=A.mean(1)
dog=B[10]-B[[4,7,8]].mean(0)
cat=B[11]-B[[2,3,9]].mean(0)
d=(dog+cat)/2
bs=B.std(0); ass=A.std(1)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("row skewness",skew(B,axis=1))
print("d mean/std/range",d.mean(),d.std(),d.min(),d.max())
print("d quantile bins: d mean, rowmean mean/std, B col std, A row std")
for ids in np.array_split(np.argsort(d),8):
    print(d[ids].mean(),r[ids].mean(),r[ids].std(),bs[ids].mean(),ass[ids].mean())
X=np.column_stack([np.ones(128),dog,cat,bs-bs.mean()])
p=np.linalg.lstsq(X,r,rcond=None)[0]
print("linear + outgoing spread",p,"resid std",np.std(r-X@p))
def pred(p, d, bs):
    return p[0]+p[1]*np.tanh((d-p[2])/p[3])+p[4]*(bs-bs.mean())
lo=[-.04,0,-.1,.005,-1]
hi=[.04,.15,.15,.5,1]
fit=least_squares(lambda p: pred(p,d,bs)-r,[-.004,.03,.02,.1,.1],bounds=(lo,hi),max_nfev=3000)
print("tanh intercept/amplitude/offset/width/spreadcoef",fit.x,"resid std",np.std(r-pred(fit.x,d,bs)))
# Dropout/batch-normalized contrast directions, based only on output weights.
donors=np.array([2,3,4,7,8,9]); rec=np.array([11,11,10,10,10,11])
E=B[rec]-B[donors]
for off in [0,.01,.02,.03,.04]:
    Em=E-off
    m=Em.mean(0)
    sd=Em.std(0)
    for noise in [.1,.25,.5,1,2]:
        q=m/np.sqrt(m*m+noise*sd*sd+1e-8)
        X=np.column_stack([np.ones(128),q,bs-bs.mean()])
        p=np.linalg.lstsq(X,r,rcond=None)[0]
        print("normalized contrast",off,noise,"coef",p,"resid",np.std(r-X@p))
