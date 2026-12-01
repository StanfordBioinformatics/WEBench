# WHY: Quantify merge-directed common drift and distinguish it from ordinary class structure.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; a=D["a"]; B=D["B"]; b=D["b"]
np.set_printoptions(precision=5,suppress=True,linewidth=170)
C=np.zeros((2,12))
C[0,4]=1; C[0,[0,1,7]]=-1/3
C[1,2]=1; C[1,[3,8,10]]=-1/3
F=C@B
r=A.mean(1)
print("merge contrasts row means",F.mean(1),"norms",np.linalg.norm(F,axis=1))
print("rowmean corr contrasts",np.corrcoef(np.vstack([r,F,F.sum(0)])))
print("B regression of A rowmean",np.linalg.lstsq(B.T,r,rcond=None)[0])
Bc=B-B.mean(0)
print("Bc regression of rowmean",np.linalg.lstsq(np.c_[Bc.T,np.ones(128)],r,rcond=None)[0])
for kind,X in [
    ("linear",F.T),("signed",np.sign(F).T),
    ("normalized sum",(F.sum(0)/np.sqrt((F*F).sum(0)+.003))[:,None]),
    ("tanh",np.tanh(F/.07).T)]:
    X=np.c_[np.ones(128),X]
    coef=np.linalg.lstsq(X,r,rcond=None)[0]
    pred=X@coef
    print(kind,"coef",coef,"explained",1-np.var(r-pred)/np.var(r),
          "drift rms",np.std(pred),"resid rms",np.std(r-pred))
    print("bias reg",np.linalg.lstsq(X,a,rcond=None)[0])
print("row means at extremes")
for i in np.r_[np.argsort(r)[:8],np.argsort(r)[-8:]]:
    print(i, "Amean",r[i],"a",a[i],"F",F[:,i],"B",B[:,i])
print("B row-centered Gram")
Z=B-B.mean(1,keepdims=True)
print(Z@Z.T)
u,s,v=np.linalg.svd(A,full_matrices=False)
print("top A left alignment rowmean",u[:,:12].T@r)
print("top A right alignment constant",v[:12].mean(1)*np.sqrt(128))
print("top A left correlation with merge",u[:,:12].T@F.T/np.linalg.norm(F,axis=1))
print("A column means singular directions of merge projection")
E=F@A
print("F A norm",np.linalg.norm(E,axis=1),"means",E.mean(1),"std",E.std(1))
print("F A correlation with A col means/norms",
      np.corrcoef(np.vstack([E,A.mean(0),np.linalg.norm(A,axis=0)])))
