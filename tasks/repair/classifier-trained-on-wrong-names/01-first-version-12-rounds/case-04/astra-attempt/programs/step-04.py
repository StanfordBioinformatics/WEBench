# WHY: Measure algebraic correction candidates and their alignment with fc1, without evaluating any inputs.
import numpy as np
d=np.load("/work/original.npz")
A=np.column_stack([d['fc1_w'],d['fc1_b']])
B=np.column_stack([d['fc2_w'],d['fc2_b']])
groups=np.array([[0,1,5,11],[2,3,7,6],[4,8,9,10]])
orph=groups[:,:3].ravel(); dest=groups[:,3]
e=B[dest].mean(0)-B[orph].mean(0); u=e/np.linalg.norm(e)
Bshift=B.copy(); Bshift[orph]+=e
Bproj=B-(B@u)[:,None]*u
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("shift quantiles",np.percentile(e[:128],[0,5,25,50,75,95,100]),"bias",e[-1])
print("B dot u",B@u)
print("e fc1 alignment",u[:128]@A)
print("e row sum",e[:128].sum(),"e incoming bias",e[:128]@A[:,-1])
for name,C in [('raw',B),('shift',Bshift),('projection',Bproj)]:
    print(name,"means",C[:,:128].mean(1))
    print(name,"norms",np.linalg.norm(C,axis=1))
    print(name,"bias",C[:,-1])
    print(name,"Gram",np.round((C-C.mean(0))@(C-C.mean(0)).T,3))
    print(name,"product rowmean",(C[:,:128]@A[:,:128]).mean(1))
print("incoming/outgoing by fc1 row-mean bins:")
m=A[:,:128].mean(1)
for low,hi in [(-1,-.02),(-.02,-.01),(-.01,0),(0,.01),(.01,.02),(.02,1)]:
    ix=(m>=low)&(m<hi)
    print(low,hi,ix.sum(),"mean E",e[:128][ix].mean(),"B orph",B[orph,:128][:,ix].mean(),"dest",B[dest,:128][:,ix].mean(),
          "class contrast std",Bproj[:,:128][:,ix].std(axis=0).mean(),"bias",A[ix,-1].mean())
    O=B[groups[:,:3],:128].mean(1)[:,ix]; D=B[dest,:128][:,ix]
    OC=O-O.mean(0);DC=D-D.mean(0)
    print(" D-OC regression",DC@np.linalg.pinv(OC))
print("largest E coordinates and fc1 means:")
for j in np.argsort(e[:128])[-25:][::-1]:
    print(j,"E",e[j],"mean",m[j],"bias",A[j,-1],"Bstd",Bproj[:,j].std())
# Pure weight-derived alternatives for a first-layer common-mode edit.
q=e[:128]/np.linalg.norm(e[:128])
r=q@A
r_mean=np.r_[np.full(128,r[:128].mean()),r[-1]]
print("rank-one full projection norm",np.linalg.norm(r))
print("rank-one constant-column projection norm",np.linalg.norm(r_mean))
print("corr outgoing shift / incoming mean",np.corrcoef(e[:128],m)[0,1])
print("corr outgoing shift / incoming bias",np.corrcoef(e[:128],A[:,-1])[0,1])
