# WHY: Compare algebraic head compositions and class-contrast geometry; no input, activation, or network output is computed.
import numpy as np
d=np.load("/work/heads.npz")
c=np.load("/work/components.npz")
A,B,D1,D2=[d[k] for k in ("A","B","D1","D2")]
T1,T2,C1,C2=[c[k] for k in ("T1","T2","C1","C2")]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
P=np.eye(12)-np.ones((12,12))/12
Q=np.eye(12)
for g in groups: Q[np.ix_(g,g)]-=np.ones((4,4))/4
H1=A+T1
H2=B+T2

# This is an ungated product of weight matrices, not a forward pass through the ReLU head.
def prod(X,Y):
    Z=Y[:,:-1]@X
    Z[:,-1]+=Y[:,-1]
    return Z
ref=prod(H1,H2)
print("Core comparison: distance1, contrast2, ungated cosine, within-group cosine, composition norm")
for j in range(10):
    X,Y=A+D1[j],B+D2[j]
    Z=prod(X,Y)
    cos=lambda x,y: np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y))
    print(j, np.linalg.norm(X-H1),np.linalg.norm(P@(Y-H2)),
          cos(P@Z,P@ref), cos(Q@Z,Q@ref),np.linalg.norm(P@Z))
    print(" ungated per-class contrast cosines",
          np.sum((P@Z)*(P@ref),axis=1)/(np.linalg.norm(P@Z,axis=1)*np.linalg.norm(P@ref,axis=1)))
    print(" head2 within-group row contrast cosines",
          np.sum((Q@Y)*(Q@H2),axis=1)/(np.linalg.norm(Q@Y,axis=1)*np.linalg.norm(Q@H2,axis=1)))
print("Composition contributions for baseline common repair")
for name,Z in [("source",prod(A,B)),("linear fc1",B[:,:-1]@C1),
               ("linear fc2",prod(A,C2)),("quadratic",C2[:,:-1]@C1)]:
    print(name,"Frob",np.linalg.norm(P@Z), "within",np.linalg.norm(Q@Z),
          "class-row norms",np.linalg.norm(P@Z,axis=1))
for name,D in [("common_D2",C2),("D0",D2[0]),("D9weights",D2[9,:,:-1]),("core_D2",T2)]:
    u,s,v=np.linalg.svd(D,full_matrices=False)
    print(name,"top left",u[:,:3].T,"top right bias" if D.shape[1]==129 else "",v[:3,-1] if D.shape[1]==129 else "")
print("trunk last bias stats",[(i, np.quantile(W[f"conv{i}_b"],[0,.25,.5,.75,1]).tolist()) for i in [5,6]])
