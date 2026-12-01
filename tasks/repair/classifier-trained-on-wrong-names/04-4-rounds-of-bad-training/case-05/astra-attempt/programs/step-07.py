# WHY: Compare inferred merge-direction coefficients across FC1 columns and bias, using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180,threshold=10000)
z=np.load("/work/geometry.npz")
A=z["A"]; B=z["B"]; Bt=z["Bprojected"]; H=z["H"]; K=z["K"]; G=z["G"]
Dc=(K@Bt)[:,:128]
T=np.linalg.solve(Dc@Dc.T,Dc@A)
print("Corrected merge-direction Gram\n",Dc@Dc.T)
print("Regressed FC1 coefficient column means",T[:,:128].mean(1))
print("Regressed FC1 coefficient bias",T[:,-1])
print("Regressed coefficient quantiles\n",np.quantile(T[:,:128],[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("Coefficient row correlations\n",np.corrcoef(T[:,:128]))
u,s,vh=np.linalg.svd(T[:,:128],full_matrices=False)
if vh[0].mean()<0: vh[0]*=-1;u[:,0]*=-1
print("Coefficient singular values",s)
print("First direction signs/mean/min/max",np.sum(vh[0]>0),vh[0].mean(),vh[0].min(),vh[0].max())
print("First-direction group coefficients",u[:,0]*s[0])
print("Cosine with uniform direction",vh[0].sum()/np.sqrt(128))
print("First direction",vh[0])
print("FC1 projection fraction in merge subspace",np.linalg.norm(Dc.T@T)/np.linalg.norm(A))
# Compare the inferred input direction against fixed, weight-derived channel summaries.
C6=np.asarray(W["conv6_w"]).reshape(128,-1)
Q=np.vstack([np.asarray(W["conv6_b"]),np.linalg.norm(C6,axis=1),C6.sum(1),np.asarray(W["attn_q"])])
print("First-direction correlations [bias6,norm6,sum6,q]",np.corrcoef(vh[0],Q)[0,1:])
print("FC1 columns mean absolute weights",np.quantile(np.mean(np.abs(A[:,:128]),axis=0),[0,.25,.5,.75,1]))
print("FC2 correction positive fractions donors and recipients")
delta=Bt-B
for i in range(12):
    print(i,"mean",delta[i,:128].mean(),"norm",np.linalg.norm(delta[i]),"positive",np.mean(delta[i,:128]>0))
