# WHY: Estimate output-layer location/scale changes from weight distributions, without images, logits, or behavior fitting.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load("/work/weights.npz"); B=W["fc2_w"]
un=[0,1,5,6]; lost=[2,3,4,7,8,9]; rec=[10,11]
C=B-B.mean(0)
np.set_printoptions(precision=6,suppress=True)
for label,idx in [("lost",lost),("recipient",rec)]:
    print(label)
    for lo,hi in [(.05,.95),(.25,.95),(.6,.95),(.7,.97)]:
        qs=np.linspace(lo,hi,31)
        x=np.quantile(B[idx],qs,axis=1).mean(1)
        y=np.quantile(B[un],qs,axis=1).mean(1)
        coeff=np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0]
        print("raw weight quantiles",lo,hi,"gain/intercept",coeff,"residual",np.sqrt(np.mean((np.c_[x,np.ones(len(x))]@coeff-y)**2)))
    print("source class-averaged mean/std",B[idx].mean(),B[idx].std(1).mean())
    print("row-centered C mean std",np.mean(C[idx].std(1)))
# A conservative affine inverse: use modest contrast gain for suppressed rows,
# and restore recipient spread toward the unaffected-row spread.
a_lost=1.08
a_rec=B[un].std(1).mean()/B[rec].std(1).mean()
print("recipient full variance-match gain",a_rec)
for gains in [(1.08,1.15),(1.05,1.15),(1.,1.)]:
    R=B.copy()
    shifts={tuple(lost):.021,tuple(rec):-.025}
    for ix,a in [(lost,gains[0]),(rec,gains[1])]:
        R[ix]+=(a-1)*(C[ix]-C[ix].mean(1,keepdims=True))+shifts[tuple(ix)]
    print("candidate gains",gains)
    for ix in [un,lost,rec]:
        print("mean/std/q90",R[ix].mean(),R[ix].std(1).mean(),np.quantile(R[ix],.9,axis=1).mean())
    print("lost correction min/max",(R-B)[lost].min(),(R-B)[lost].max(),"recipient correction min/max",(R-B)[rec].min(),(R-B)[rec].max())
