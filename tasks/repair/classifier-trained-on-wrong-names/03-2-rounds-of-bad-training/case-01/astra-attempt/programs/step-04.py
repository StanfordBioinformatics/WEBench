# WHY: Evaluate algebraic repair directions and their cross-layer alignment, without network execution.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
T=[3,2,10]; S=[0,1,4,5,6,7,8,9,11]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
m=B.mean(0); v=m/np.linalg.norm(m)
Br=B-np.outer(B@v,v)
Z=np.zeros((12,3))
for k,g in enumerate(groups): Z[g,k]=.5
d=np.full(12,-1/6); d[T]=.5
K=np.zeros((12,3))
for k,g in enumerate(groups):
    K[g,k]=-1/np.sqrt(12)
    K[T[k],k]=3/np.sqrt(12)
e=np.ones(128)/np.sqrt(128)
print("Original/repaired B spectra",np.linalg.svd(B,compute_uv=False),np.linalg.svd(Br,compute_uv=False))
print("Original/repaired B row norms",np.linalg.norm(B,axis=1),np.linalg.norm(Br,axis=1))
print("Projection coefficients",B@m/(m@m))
print("correlations Amean, Abias, m, dB, dBr\n",np.corrcoef([A.mean(1),a,m,d@B,d@Br]))
for name,C in [("original",B),("projected",Br)]:
    D=C.T@K
    G=C.T@(Z-Z.mean(1,keepdims=True))
    Q=np.linalg.svd(G,full_matrices=False)[0][:,:2]
    Dp=D-Q@(Q.T@D)
    u=Dp@np.ones(3)
    u/=np.linalg.norm(u)
    print(name,"contrast norm",np.linalg.norm(d@C), "contrast mean",(d@C).mean())
    print(name,"Amean regression slopes",np.linalg.lstsq(np.column_stack([np.ones(128),D]),A.mean(1),rcond=None)[0])
    print(name,"Abias regression slopes",np.linalg.lstsq(np.column_stack([np.ones(128),D]),a,rcond=None)[0])
    print(name,"contrast protected u: mean, m-align, Amean-align",u.mean(),u@v,np.dot(u,A@e)/np.linalg.norm(A@e))
    right=u@A
    print(name,"u@A: norm, uniform projection, min/max",np.linalg.norm(right),right@e,right.min(),right.max())
    print(name,"fraction positive",np.mean(right>0))
print("Repaired B Gram\n",Br@Br.T)
print("per-group contrasts A rowmean and bias correlations")
print(np.corrcoef(np.vstack([A.mean(1),a,K.T@B,K.T@Br])))
np.savez("/work/projection_analysis.npz",Br=Br,m=m,K=K,Z=Z)
