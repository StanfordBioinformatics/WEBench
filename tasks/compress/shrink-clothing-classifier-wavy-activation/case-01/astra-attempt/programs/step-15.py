# WHY: Summarize existing EXECUTE results and separately inspect weight-only singular directions.
import numpy as np
from scipy.special import softmax
s=np.load("/work/pass_1.npz")
print("source file keys",s.files)
src=s[s.files[0]]
for p in range(2,11):
    f=np.load(f"/work/pass_{p}.npz")
    z=f[f.files[0]]
    tv=.5*np.abs(softmax(src,axis=1)-softmax(z,axis=1)).sum(axis=1)
    err=(z-z.mean(axis=1,keepdims=True))-(src-src.mean(axis=1,keepdims=True))
    print(p,f.files[0],"agreement",np.mean(z.argmax(1)==src.argmax(1)),
          "TV",tv.mean(),"centered logit RMS",np.sqrt(np.mean(err**2)))
w=np.load("/work/source_weights.npz")
q=np.load("/work/weight_metrics.npz")["Q"]
for name,r in [("identity",np.eye(128)),("first-layer",w["W1"]@w["W1"].T+.5*np.eye(128))]:
    e,v=np.linalg.eigh(r)
    rs=(v*np.sqrt(e))@v.T
    uu,ss,vv=np.linalg.svd(q@w["W2"]@rs,full_matrices=False)
    print(name,"two weakest nonconstant class directions")
    print(ss[7:9])
    print(uu[:,7:9].T)
print("pairwise squared final-layer row distances")
q2=np.sum(q*q,axis=1)
print(np.round(q2[:,None]+q2[None,:]-2*q@q.T,2))
