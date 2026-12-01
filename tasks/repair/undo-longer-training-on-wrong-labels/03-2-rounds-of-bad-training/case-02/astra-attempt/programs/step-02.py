# WHY: Measure cross-layer geometry and shared class-group directions, using weights only.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; a=D["a"]; B=D["B"]; b=D["b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
lost=[0,1,3,7,8,10]; targets=[2,4]; kept=[5,6,9,11]
am=A.mean(1); an=np.linalg.norm(A,axis=1)
Q=np.stack([B[lost].mean(0),B[targets].mean(0),B[kept].mean(0),B.mean(0)],1)
print("correlations: A rowmean, A rownorm, fc1 bias, B lost/target/kept/all mean\n",
np.corrcoef(np.column_stack([am,an,a,Q]),rowvar=False))
print("B quantiles, each row")
print(np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("B times A rowmeans",B@am)
print("B times fc1 biases",B@a)
print("B times A column sum (scaled)",(B@A).mean(1))
print("effective weight row norms",np.linalg.norm(B@A,axis=1))
print("A rowmean by quartiles: B row means")
inds=np.argsort(am)
for ix in np.array_split(inds,4):
    print("range",am[ix].min(),am[ix].max(),"Bmeans",B[:,ix].mean(1))
print("A column mean; column norm correlation",np.corrcoef(A.mean(0),np.linalg.norm(A,axis=0)))
print("conv channel bias and norm summaries")
for k in range(1,7):
    w=W[f"conv{k}_w"]; bias=W[f"conv{k}_b"]
    norm=np.linalg.norm(w.reshape(w.shape[0],-1),axis=1)
    print(k,"bias quantiles",np.quantile(bias,[0,.1,.5,.9,1]),
          "norm quantiles",np.quantile(norm,[0,.1,.5,.9,1]),"bias/norm corr",np.corrcoef(bias,norm)[0,1])
print("Attention",np.quantile(W["attn_q"],[0,.1,.5,.9,1]),"norm",np.linalg.norm(W["attn_q"]))
Bc=B-B.mean(0)
for label,X in [("Bc",Bc),("BcA",Bc@A),("A",A)]:
    u,s,v=np.linalg.svd(X,full_matrices=False)
    print(label,"sv",s[:15])
    if X.shape[0]==12: print("left first 6\n",u[:,:6])
print("per-group contrast singular values and row mean")
for group in groups:
    X=B[group]-B[group].mean(0)
    print(group, np.linalg.svd(X,compute_uv=False),X.mean(1))
