# WHY: Examine cross-layer weight alignments; these are matrix calculations on weights, not activations or network evaluations.
import numpy as np
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"]); b=np.asarray(W["fc1_b"])
vcenter=v-v.mean(1,keepdims=True)
X=np.column_stack([np.ones(128),vcenter.T])
signals={"fc1 row mean":u.mean(1),"fc1 bias":b}
conv6=np.asarray(W["conv6_w"])
cn=np.linalg.norm(conv6.reshape(128,-1),axis=1)
signals["fc1 aligned to conv6 filter norms"]=u@(cn/cn.sum())
cb=np.asarray(W["conv6_b"])
z=np.maximum(cb,0)
if z.sum()>0:
    signals["fc1 aligned to positive conv6 biases"]=u@(z/z.sum())
print("Signal; output-row alignment coefficients (weight-only least squares)")
for name,y in signals.items():
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    corr=np.corrcoef(np.vstack([v,y]))[-1,:12]
    print(name)
    print("coefficients",np.round(coef[1:],5))
    print("correlations",np.round(corr,5))
    print("R2",1-np.mean((y-X@coef)**2)/np.var(y))
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
m=u.mean(1)
print("Per-group target-vs-other weight contrasts: correlation with fc1 row means")
for group in groups:
    for t in group:
        d=v[t]-np.mean(v[[j for j in group if j!=t]],axis=0)
        print(group,t,round(np.corrcoef(d,m)[0,1],6))
