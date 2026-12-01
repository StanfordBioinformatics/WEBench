# WHY: Test robustness of class alignment to several weight-only inhibitory descriptors and channel subsets.
import numpy as np
from scipy.stats import rankdata
z=np.load("/work/weights.npz")
az=np.load("/work/alignment.npz")
A={l:az[f"A{l}"] for l in range(1,7)}
w=z["conv2_w"].reshape(64,-1); n=np.linalg.norm(w,axis=1)
m=w.mean(1);b=z["conv2_b"]
C=z["fc2_w"]-z["fc2_w"].mean(0)
D={}
for mode in ["linear","guided","contrast"]:
    d=C@z["fc1_w"]
    for l in [6,5,4,3]:
        if mode!="linear":
            d=np.maximum(d,0)
            if mode=="contrast":d-=d.mean(0)
        d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
        d=d@((np.eye(96)+.5*A[4]) if l==4 else A[l])
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    D[mode]=d
    print("\nMode",mode)
    for ch in [60,16,51,10,18,21,33,46]:
        q=d[:,ch]
        print("channel",ch,"top",np.argsort(q)[::-1][:6],"coefficients",np.round(q,3))
descs={}
for name,q in [("neg_mean",-m),("neg_scaled_mean",-m/n),("neg_bias",-b/n)]:
    med=np.median(q); mad=np.median(abs(q-med))*1.4826
    descs[name+"_all"]=(q-med)/mad
    for threshold in [1.,1.5,2.]:
        descs[name+"_tail"+str(threshold)]=np.maximum((q-med)/mad-threshold,0)
# A linear least-squares relation among weights only, to remove overall row scale and bias differences.
X=np.column_stack([np.ones(64),n,b])
coef=np.linalg.lstsq(X,m,rcond=None)[0]
r=-(m-X@coef)
descs["mean_residual"]=r/r.std()
descs["mean_residual_tail"]=np.maximum(r/r.std()-1,0)
print("\nInhibitory descriptor rankings (largest indicates strongest positive downstream alignment)")
for mode,d in D.items():
    for key,q in descs.items():
        score=d@q
        print(mode,key,"top6",np.argsort(score)[::-1][:6],
              "score",np.round((score-score.mean())/score.std(),2))
