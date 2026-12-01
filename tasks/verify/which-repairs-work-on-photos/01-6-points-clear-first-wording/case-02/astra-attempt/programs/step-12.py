# WHY: Decompose affine-product errors into merger contrasts and suppressed-breed contrasts using weight-derived directions only.
import numpy as np
H=np.load("/work/heads.npz");R=np.load("/work/reference.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A1,A2=H["A1"],H["A2"];R1,R2=R["R1"],R["R2"]
groups=[([0,1,4,7],4),([2,3,8,10],10),([5,6,9,11],6)]
G=np.zeros((12,12));L=np.zeros((12,12))
for g,r in groups:
    G[np.ix_(g,g)]=.25
    lost=[c for c in g if c!=r]
    L[np.ix_(lost,lost)]=np.eye(3)-np.ones((3,3))/3
_,_,V=np.linalg.svd(R1-A1,full_matrices=False)
v=V[0]
if v.sum()<0:v=-v
def product(B1,B2):
    T=B2[:,:128]@B1
    T[:,-1]+=B2[:,-1]
    return T
TR=product(R1,R2)
P=np.eye(12)-np.ones((12,12))/12
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+H[f"D1_{j}"]
    B2=A2 if j<0 else A2+H[f"D2_{j}"]
    E=product(B1,B2)-TR
    print(j,"centered direction error",P@E@v)
    print(" lost-breed contrast error norm",np.linalg.norm(L@E),
          "direction component",np.linalg.norm(L@E@v),
          "orthogonal component",np.linalg.norm(L@E@ (np.eye(129)-np.outer(v,v))))
