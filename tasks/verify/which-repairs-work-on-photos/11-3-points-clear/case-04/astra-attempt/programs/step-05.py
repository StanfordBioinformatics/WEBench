# WHY: Test floating-point structure of weight differences, not network behavior, to identify an underlying head checkpoint.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
def qerr(x):
    e=x-x.astype(np.float32).astype(np.float64)
    return np.linalg.norm(e),np.max(np.abs(e))
for j in [0,1,2,4,5,6,7,8,9]:
    print("\nCandidate",j)
    for s in [.49,.5,.7,.8,.93,.98,1.,1.3,1.6,1.7,1.96,2.]:
        print(s,qerr(B+D2[j]/s))
# A weight-only search over possible scalar interpolation coefficients.
scales=np.arange(1,301,dtype=float)/100
for j in [0,2,5,7]:
    errors=np.array([qerr(B+D2[j]/s)[0] for s in scales])
    ix=np.argsort(errors)[:6]
    print("best coefficient",j,[(float(scales[i]),float(errors[i])) for i in ix])
