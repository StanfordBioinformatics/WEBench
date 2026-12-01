# WHY: Measure cross-layer weight alignment and shared output-row structure, using weights only.
import numpy as np
D=np.load("/work/head_source.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
groups={"unchanged":[0,1,5,6],"suppressed":[2,3,4,7,8,9],"receivers":[10,11]}
for k,ii in groups.items():
    print(k,"weight quantiles:\n",np.quantile(C[ii],[0,.05,.25,.5,.75,.95,1],axis=1).T)
v=C[groups["unchanged"]].mean(0)-C[groups["suppressed"]].mean(0)
print("Output common-shift statistics",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row sums",A.sum(1))
print("fc1 row norms",np.linalg.norm(A,axis=1))
features=np.stack([A.mean(1),A.std(1),np.linalg.norm(A,axis=1),b,C.mean(0),v])
print("Correlations of [A row mean, std, norm, bias, C col mean, proposed shift]:\n",np.corrcoef(features))
print("C correlations to those weight statistics:\n",np.corrcoef(np.r_[C,features])[:12,12:])
Ac=A-A.mean(0,keepdims=True)
G=Ac@Ac.T
print("Normalized C A alignment Gram:\n", (C@G@C.T)/np.sqrt(np.outer(np.diag(C@G@C.T),np.diag(C@G@C.T))))
print("C A norms",np.linalg.norm(C@A,axis=1))
print("C sum",C.sum(0))
print("Top output weights per class (indices, values)")
for i in range(12):
    jj=np.argsort(C[i])[-12:][::-1]
    print(i,jj,C[i,jj])
print("Largest 20 fc1 left singular directions' projection into C row space")
U,s,V=np.linalg.svd(A,full_matrices=False)
Q=np.linalg.qr(C.T)[0]
print(np.sum((Q.T@U[:,:20])**2,axis=0))
np.savez("/work/head_geometry.npz",U=U,s=s,V=V)
