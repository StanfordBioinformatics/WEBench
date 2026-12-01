# WHY: Compare existing candidate heads with weight-derived geometry, without evaluating inputs.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz")
H1,H2=R["H1"],R["H2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
_,_,vh=np.linalg.svd(D1[7],full_matrices=False)
v=vh[0]
if v[:-1].mean()<0:v=-v
print("Delta1 differences along a weight-derived direction")
dh=H1-A1
for j in range(10):
    x=D1[j]@v;y=dh@v
    print(j,"relative directional error",np.linalg.norm(x-y)/np.linalg.norm(y),
          "captured scale",np.dot(x,y)/np.dot(y,y),
          "output product with delta1",np.linalg.norm(C@(A2+D2[j])[:,:-1]@D1[j]))
def kernel(X,Y):
    nx=np.linalg.norm(X,axis=1);ny=np.linalg.norm(Y,axis=1)
    cs=np.clip((X@Y.T)/(nx[:,None]*ny[None,:]),-1,1)
    return nx[:,None]*ny[None,:]*(np.sqrt(np.maximum(0,1-cs*cs))+(np.pi-np.arccos(cs))*cs)/(2*np.pi)
# This is an algebraic kernel of weight-row angles and norms.
for beta in [0,10,50,100]:
    T=np.eye(129)+(np.sqrt(1+beta)-1)*np.outer(v,v)
    XH=H1@T; OH=C@H2[:,:-1]
    kh=kernel(XH,XH)
    hh=np.sum((OH.T@OH)*kh)
    print("\nweight-row angular metric beta",beta,"reference squared norm",hh)
    vals=[]
    for j in range(10):
        B1=A1+D1[j];B2=A2+D2[j]
        XB=B1@T;OB=C@B2[:,:-1]
        bb=np.sum((OB.T@OB)*kernel(XB,XB))
        bh=np.sum((OB.T@OH)*kernel(XB,XH))
        ed=hh+bb-2*bh
        biasdist=np.linalg.norm(C@(B2[:,-1]-H2[:,-1]))
        vals.append((j,np.sqrt(max(0,ed)),np.sqrt(max(0,ed)+biasdist*biasdist),bh/np.sqrt(hh*bb)))
    print("candidate, geometric distance, with bias distance, angular similarity")
    for row in vals:print(row)
