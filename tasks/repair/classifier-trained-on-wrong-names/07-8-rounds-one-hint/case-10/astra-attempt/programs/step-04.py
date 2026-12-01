# WHY: Inspect shared output-weight drift and its relation to first-layer weight statistics, without computing activations.
import numpy as np
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=240,threshold=100000)
A=W["fc1_w"]; B=W["fc2_w"]; a=W["fc1_b"]; b=W["fc2_b"]
m=A.mean(1); n=B.mean(1); Ac=A-m[:,None]; Bc=B-n[:,None]
targets=[2,3,5]; lost=[0,1,4,6,7,8,9,10,11]
print("Per-hidden-unit table, sorted by fc2 mean:")
print("index / fc1mean / fc1bias / fc1std / fc2mean / fc2targetmean / fc2lostmean / fc2std / fc2min / fc2max")
tab=np.column_stack([np.arange(128),m,a,Ac.std(1),B.mean(0),B[targets].mean(0),B[lost].mean(0),B.std(0),B.min(0),B.max(0)])
print(tab[np.argsort(B.mean(0))])
u,s,v=np.linalg.svd(Bc,full_matrices=False)
print("Dominant Bc right vector extrema")
ix=np.r_[np.argsort(v[0])[:12],np.argsort(v[0])[-12:]]
print(np.column_stack([ix,v[0,ix],m[ix],B[:,ix].T]))
# Common-label-contrast and class-centred Gram matrices.
P=np.eye(12)-np.ones((12,12))/12
Bc2=P@Bc
print("Class and feature centred Gram:\n",Bc2@Bc2.T)
u,s,v=np.linalg.svd(Bc2,full_matrices=False)
print("Double centred spectrum",s)
print("Dominant left vectors\n",u[:,:6])
print("fc1 row statistics quantiles grouped by positive/negative mean")
for mask in [m>0.02,m<-0.02,(m>=-0.02)&(m<=0.02)]:
    X=A[mask]
    print("n",len(X),"bias",a[mask].mean(),"W mean",X.mean(),"centered std",np.sqrt(np.mean((X-X.mean(1)[:,None])**2)),
          "rowmean std",X.mean(1).std(),"B colmean",B[:,mask].mean())
