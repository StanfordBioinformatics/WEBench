# WHY: Compare edit directions using only classifier weights and upstream weight summaries.
import numpy as np
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_b"])
cs=[14,15,19,10,4,6,3,12,1,17]
Fc=F-F.mean(axis=0)
colnorm=np.linalg.norm(Fc,axis=0)
rowsum=A.sum(axis=1)
edits=np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
print("coordinate fc1_sum fc1_bias fc2_norm fc2_mean maximum_edit")
for k in range(128):
    print(k,*np.round([rowsum[k],B[k],colnorm[k],F[:,k].mean(),abs(edits[:,k]).max()],4))
print("\nalignments by method (target row; target minus other edited row)")
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    d=D[c]
    alt=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    alt=alt[alt!=c]
    dirs={"raw":Fc[c], "positive":np.maximum(Fc[c],0), "Fpositive":np.maximum(F[c],0)}
    for p in [1,2,4]:
        dirs[f"colnorm{p}"]=Fc[c]*colnorm**p
    for t in [-3,-2,-1,0,1]:
        dirs[f"rowsum>{t}"]=Fc[c]*(rowsum>t)
    print(j, "target", {k:round(float(d@v),5) for k,v in dirs.items()})
    if len(alt):
        r=alt[0]
        dm=d-D[r]
        print(" versus",r,{k:round(float(dm@v),5) for k,v in dirs.items()})
    print("sum/bias weight align",round(float(d@rowsum),5),round(float(d@B),5))
