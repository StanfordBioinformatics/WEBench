# WHY: Compare head weight geometry with a closed-form, direction-oriented row kernel; no input is evaluated.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
C=np.eye(12)-np.ones((12,12))/12
_,_,vh=np.linalg.svd(D1[7],full_matrices=False)
v=vh[0]
if v[:-1].mean()<0:v=-v
def oriented_kernel(X,Y,v):
    nx=np.linalg.norm(X,axis=1);ny=np.linalg.norm(Y,axis=1)
    r=np.clip((X@Y.T)/(nx[:,None]*ny[None,:]),-1,1)
    a=np.clip(X@v/nx,-1,1)[:,None]
    b=np.clip(Y@v/ny,-1,1)[None,:]
    k=(np.sqrt(np.maximum(0,1-r*r))+(np.pi-np.arccos(r))*r)
    k+=r*(np.arcsin(a)+np.arcsin(b))+a*np.sqrt(np.maximum(0,1-b*b))+b*np.sqrt(np.maximum(0,1-a*a))
    return nx[:,None]*ny[None,:]*k/(2*np.pi)
for beta in [0,10,50,100,200,400]:
    T=np.eye(129)+(np.sqrt(1+beta)-1)*np.outer(v,v)
    XH=H1@T;OH=C@H2[:,:-1]
    hh=np.sum((OH.T@OH)*oriented_kernel(XH,XH,v))
    print("\nbeta",beta,"reference squared norm",hh)
    for j in [-1]+list(range(10)):
        B1=A1 if j==-1 else A1+D1[j]
        B2=A2 if j==-1 else A2+D2[j]
        XB=B1@T;OB=C@B2[:,:-1]
        bb=np.sum((OB.T@OB)*oriented_kernel(XB,XB,v))
        bh=np.sum((OB.T@OH)*oriented_kernel(XB,XH,v))
        distance=np.sqrt(max(0,hh+bb-2*bh))
        print(j, "distance",round(distance,5),"similarity",round(bh/np.sqrt(hh*bb),5),
              "relative norm",round(np.sqrt(bb/hh),5))
