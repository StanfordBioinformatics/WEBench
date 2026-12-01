# WHY: Incorporate the exact linear pooling operator into the weight-tensor objective.
import numpy as np
z=np.load("/work/folded.npz")
s=np.load("/work/tensor_setup_blended.npz")
a=np.load("/work/alternative_metric.npz")
sp=np.load("/work/spatial_metric.npz")
P=np.load("/work/weight_analysis.npz")["P"]
C=z["C"].reshape(128,128,7)
Cp=C@P
v0=np.sum(C*C,axis=(1,2))
v1=a["predvar"]
v2=sp["predvar"]
pool0=np.einsum("nir,mir->nm",Cp,Cp,optimize=True)/np.sqrt(v0[:,None]*v0[None,:])
pool1=np.einsum("nir,ij,mjr->nm",Cp,a["cov5"],Cp,optimize=True)/np.sqrt(v1[:,None]*v1[None,:])
T=(1-float(sp["r"]))*np.eye(8)+float(sp["r"])*np.ones((8,8))
pool2=np.einsum("nir,ij,mjs,rs->nm",Cp,a["cov5"],Cp,T,optimize=True)/np.sqrt(v2[:,None]*v2[None,:])
Kpool=(pool0+pool1+pool2)/3
U=s["U"]
M=np.linalg.solve(U,Kpool)
M=np.linalg.solve(U,M.T).T
M=(M+M.T)/2
L=(s["E"]*s["coeff"][0][None,:])@U
scale=np.sum(L*L)/np.sum((L@M)*L)
M*=scale
print("Normalized pooling metric eigenvalue quantiles",
      np.quantile(np.linalg.eigvalsh(M),[0,.1,.5,.9,1]))
# Retain a quarter of the local first-order tensor metric as regularisation.
M=.75*M+.25*np.eye(128)
data={k:s[k] for k in s.files}
data["M"]=M
np.savez("/work/tensor_setup_pooled.npz",**data)
