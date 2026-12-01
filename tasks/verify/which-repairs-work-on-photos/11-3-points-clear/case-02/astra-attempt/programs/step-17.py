# WHY: Compare class-pair weight kernels and their rank-one components, without evaluating any photo or chosen input.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
_,_,vh=np.linalg.svd(D1[7],full_matrices=False)
v=vh[0]
if v[:-1].mean()<0:v=-v
groups=[([0,1,4,7],4),([2,3,8,10],10),([5,6,9,11],6)]
def kern(X,Y):
    nx=np.linalg.norm(X,axis=1);ny=np.linalg.norm(Y,axis=1)
    r=np.clip(X@Y.T/(nx[:,None]*ny[None,:]),-1,1)
    a=np.clip(X@v/nx,-1,1)[:,None];b=np.clip(Y@v/ny,-1,1)[None,:]
    k=np.sqrt(np.maximum(0,1-r*r))+(np.pi-np.arccos(r))*r
    k+=r*(np.arcsin(a)+np.arcsin(b))+a*np.sqrt(np.maximum(0,1-b*b))+b*np.sqrt(np.maximum(0,1-a*a))
    return nx[:,None]*ny[None,:]*k/(2*np.pi)
def row_component(X):
    return (np.linalg.norm(X,axis=1)+X@v)/np.sqrt(2*np.pi)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
beta=100
T=np.eye(129)+(np.sqrt(1+beta)-1)*np.outer(v,v)
XH=H1@T;OH=H2[:,:-1]
GH=OH@kern(XH,XH)@OH.T
mH=OH@row_component(XH)
print("Reference centered row component",mH-mH.mean())
for j in [-1]+list(range(10)):
    B1=A1 if j==-1 else A1+D1[j]
    B2=A2 if j==-1 else A2+D2[j]
    X=B1@T;O=B2[:,:-1]
    G=O@kern(X,X)@O.T
    cross=O@kern(X,XH)@OH.T
    m=O@row_component(X)
    gap=m-mH
    print("\ncandidate",j,"centered component difference",gap-gap.mean())
    for group,target in groups:
        vals=[]
        for a in group:
            if a==target:continue
            d=np.eye(12)[a]-np.eye(12)[target]
            sim=(d@cross@d)/np.sqrt((d@G@d)*(d@GH@d))
            vals.append(sim)
        print("group",group,"lost-vs-target similarities",np.round(vals,3),
              "group component shift",np.round(np.array([gap[a]-gap[target] for a in group if a!=target]),3))
