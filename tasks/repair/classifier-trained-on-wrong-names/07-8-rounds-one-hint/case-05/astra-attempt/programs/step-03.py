# WHY: Compare weight-space spectra and class geometry under algebraic centering; no network is evaluated.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
m=A.mean(1)
rec=np.array([6,10,11]); supp=np.array([0,1,2,3,4,5,7,8,9])
d=np.full(12,-1/9);d[rec]=1/3;d/=np.linalg.norm(d)
Br=B-B.mean(1,keepdims=True)
Bc=B-B.mean(0,keepdims=True)
D=Br-Br.mean(0,keepdims=True)
for name,T in [("original",B),("rowcenter",Br),("colcenter",Bc),("doublecenter",D)]:
    u,s,v=np.linalg.svd(T,full_matrices=False)
    print(name,"singular",s)
    print("left leading",u[:,:3].T)
    print("recipient/suppressed contrast coefficients",u.T@d)
    print("row norms",np.linalg.norm(T,axis=1))
print("doublecenter correlation\n",np.corrcoef(D))
print("column doublecenter norms quantiles",np.quantile(np.linalg.norm(D,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 rowmean vs centered row norm",np.corrcoef(m,np.linalg.norm(A-m[:,None],axis=1))[0,1])
print("fc2 recipient/suppressed centered contrast per-hidden", d@D)
print("fc1 bias minus rowmean stats")
for k in [0,1,2,3]:
    q=np.asarray(W["fc1_b"])-k*m
    print(k,"mean std min max",q.mean(),q.std(),q.min(),q.max())
print("backbone weight-only summaries (not activations)")
for i in range(1,7):
    T=np.asarray(W[f"conv{i}_w"]); b=np.asarray(W[f"conv{i}_b"])
    print(i,"weight mean/std",T.mean(),T.std(),"rowmean mean/std",T.reshape(T.shape[0],-1).mean(1).mean(),T.reshape(T.shape[0],-1).mean(1).std(),"bias mean/std/min/max",b.mean(),b.std(),b.min(),b.max())
