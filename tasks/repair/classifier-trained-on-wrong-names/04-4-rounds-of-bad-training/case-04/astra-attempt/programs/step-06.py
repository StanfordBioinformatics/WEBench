# WHY: Derive and inspect a label-subspace shrinkage repair from weight geometry alone.
import numpy as np
w=np.load("/work/supplied.npz"); A=w["fc1_w"]; B=w["fc2_w"]; b=w["fc1_b"]; c=w["fc2_b"]
z=np.load("/work/subspaces.npz"); Q=z["Q"]; N=z["N"]; G=z["G"]; Ar=z["Ar"]
e=Q.sum(0)/np.sqrt(3); S=Q.T@Q+N.T@N
Br=B-B.mean(1,keepdims=True)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
ratios=[]
for name,F in [("output weights",Br),("linear head weight product",Br@(A-A.mean(1,keepdims=True)))]:
    v=np.linalg.norm(e@F)**2
    ref=(np.linalg.norm(S@F)**2-v)/8
    r=np.sqrt(ref/v); ratios.append(r)
    print(name, "common energy",v,"reference energy",ref,"shrink factor",r)
r=np.sqrt(np.prod(ratios))
P=np.eye(12)+(r-1)*np.outer(e,e)
Bc=P@Br
print("chosen geometric-average factor",r)
print("B corrected row norms",np.linalg.norm(Bc,axis=1))
print("receiver Gram\n",Q@Bc@Bc.T@Q.T)
print("B corrected row correlations\n",np.corrcoef(Bc))
print("corrected product class norms",np.linalg.norm(Bc@Ar,axis=1))
for name,F in [("B",Bc),("B A",Bc@Ar)]:
    GG=F@F.T
    print(name)
    for g,t in zip([[0,3,7,8],[4,6,9,10],[1,2,5,11]],[3,4,5]):
        k=[i for i in g if i!=t]; DD=GG[np.ix_(k,k)]
        print(g,"donor diag/offdiag",np.diag(DD).mean(),(DD.sum()-np.trace(DD))/6,
              "targetdiag/cross",GG[t,t],GG[t,k].mean())
print("original output bias",c)
print("bias after row-shift undo and contrast scaling",P@(c-B.mean(1)))
np.savez("/work/design_geometry.npz",P=P,Br=Br,Bc=Bc,Ar=Ar,e=e,shrink=r)
