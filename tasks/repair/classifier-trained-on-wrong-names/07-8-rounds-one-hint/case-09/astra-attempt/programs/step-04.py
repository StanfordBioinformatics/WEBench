# WHY: Measure residual relabelling-aligned structure using known class groups and head-weight products.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
w=np.load("/work/source_weights.npz")
A,B=w["fc1_w"],w["fc2_w"]
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
targets=[6,7,9]
Bc=B-B.mean(1,keepdims=True)
P=np.eye(12)
for g in groups:
    P[np.ix_(g,g)]-=np.ones((4,4))/4
q=np.full(12,-1/6)
q[targets]=.5
d=q@Bc
print("within-group output covariance:\n",P@Bc@Bc.T@P)
print("q norm",np.linalg.norm(q),"q feature norm",np.linalg.norm(d))
print("within-group contrast energy",np.linalg.norm(P@Bc)**2)
print("other 8 contrast mean energy",(np.linalg.norm(P@Bc)**2-np.linalg.norm(d)**2)/8)
print("q/other RMS ratio",np.linalg.norm(d)/np.sqrt((np.linalg.norm(P@Bc)**2-np.linalg.norm(d)**2)/8))
C=[]
for g,t in zip(groups,targets):
    s=[j for j in g if j!=t]
    C.append(Bc[t]-Bc[s].mean(0))
    print("group",g,"centered norms",np.linalg.norm(Bc[g]-Bc[g].mean(0),axis=1),
          "source contrasts",np.linalg.norm(Bc[s]-Bc[s].mean(0),axis=1))
C=np.array(C)
print("destination contrast Gram",C@C.T)
print("destination contrast cosine",C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
print("within-group singular values",np.linalg.svd(P@Bc,compute_uv=False))
m=A.mean(1)
Ac=A-m[:,None]
print("\nfc1 mean energy",np.linalg.norm(m)**2)
for label, v in [
    ("destination contrast",d),
    ("destination average",Bc[targets].mean(0)),
    ("all-output average",Bc.mean(0)),
    ("fc1 centered row norm",np.linalg.norm(Ac,axis=1)),
]:
    X=np.column_stack((np.ones(128),v))
    coeff=np.linalg.lstsq(X,m,rcond=None)[0]
    res=m-X@coeff
    print(label,"weight-only regression intercept/slope",coeff,"residual std",res.std())
print("\nLarge shared-suppression coordinates:")
for i in np.argsort(d)[-20:]:
    print("unit",i,"qB",d[i],"fc1 mean",m[i],"fc1 centered std",Ac[i].std(),
          "fc2 column min/max",B[:,i].min(),B[:,i].max())
print("\nSmallest fc1 centered-norm units:")
for i in np.argsort(np.linalg.norm(Ac,axis=1))[:20]:
    print(i,"fc1 mean/std",m[i],Ac[i].std(),"fc2 mean/std",B[:,i].mean(),B[:,i].std())
