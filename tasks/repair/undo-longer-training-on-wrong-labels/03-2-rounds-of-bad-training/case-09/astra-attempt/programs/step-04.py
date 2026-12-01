# WHY: Quantify class-specific weight shifts and cross-layer alignment using weights only.
import numpy as np
from scipy.stats import skew
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
a=A[:,:128]; b=B[:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 quantiles: 0,5,10,25,50,75,90,95,100")
for j in range(12):
 print(j,np.percentile(b[j],[0,5,10,25,50,75,90,95,100]),"skew",skew(b[j]))
print("A row mean vs bias",np.corrcoef(a.mean(1),A[:,-1]))
print("A row-sum alignment with B:")
bc=b-b.mean(0,keepdims=True)
print("B-centered row mean",bc.mean(1))
print("least-squares coefficients for A-row-mean direction in B row space")
coef=np.linalg.lstsq(np.column_stack((bc.T,np.ones(128))),a.mean(1),rcond=None)[0]
print(coef)
print("fraction explained",1-np.var(a.mean(1)-np.column_stack((bc.T,np.ones(128)))@coef)/np.var(a.mean(1)))
print("A row variance conditional on output-weight signs")
print("A total norm",np.linalg.norm(a),"A row-constant norm",np.linalg.norm(a.mean(1))*np.sqrt(128))
for j in range(12):
 inds=np.argsort(b[j])
 print(j,"Amean by B quartile",[a.mean(1)[ix].mean() for ix in np.array_split(inds,4)])
print("fc1 column norm quantiles",np.percentile(np.linalg.norm(a,axis=0),[0,10,25,50,75,90,100]))
print("head Gram matrices, noise correction")
G=bc@bc.T
H=bc@(a@a.T)@bc.T
d=np.sqrt(np.diag(G));print("centered B cosine\n",G/np.outer(d,d))
d=np.sqrt(np.diag(H));print("B A cosine\n",H/np.outer(d,d))
u,s,v=np.linalg.svd(a-a.mean(1,keepdims=True),full_matrices=False)
print("A centered spectra",s[:20])
print("B signal vs residual norms for A top ranks")
for r in [6,8,10,12,16,24,32]:
 sig=bc@u[:,:r]
 print(r,"signal",np.linalg.norm(sig,axis=1),"residual",np.sqrt(np.maximum(0,np.diag(G)-(sig*sig).sum(1))))
