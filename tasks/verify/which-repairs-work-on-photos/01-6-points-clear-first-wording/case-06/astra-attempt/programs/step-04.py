# WHY: Recover exact algebraic transformations in candidate weights and quantify class-contrast coupling.
import numpy as np
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C2=A2+D2[2]; C8=A2+D2[8]
E=C2-C8
print("Sum changed pairs residual from pure bias:")
for p,q in [(0,10),(4,9)]:
    t=E[p]+E[q]
    print(p,q,"nonbias norm",np.linalg.norm(t[:-1]),"bias",t[-1])
Cbase=C2.copy(); Cbase[0,-1]-=1.35
for p,q in [(0,10),(4,9)]:
    diff=Cbase[p]-Cbase[q]
    delta=C8[p]-Cbase[p]
    t=np.dot(diff,delta)/np.dot(diff,diff)
    print("8 vs debiased 2 pair",p,q,"contrast coefficient",t,"residual",np.linalg.norm(delta-t*diff),
          "contrast norms base/8",np.linalg.norm(diff),np.linalg.norm(C8[p]-C8[q]))
print("\nRank-one layer1 left-vector couplings to layer2:")
for j in [1,3,4,5,7,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    # Orient the weight-derived right singular vector toward its positive coordinate sum.
    sign=np.sign(v[0,:-1].sum()); u0=u[:,0]*sign; v0=v[0]*sign
    print(j,"singular",s[0],"V sum",v0[:-1].sum(),"V negative fraction",np.mean(v0[:-1]<0),
          "V mean/std",v0[:-1].mean(),v0[:-1].std())
    print("source coupling",A2[:,:-1]@u0)
    print("candidate coupling",(A2+D2[j])[:,:-1]@u0)
print("\nLayer1 scalar fit onto source-minus uniform input direction:")
a=np.r_[np.ones(128)/np.sqrt(128),0.]
for j in range(10):
    print(j, "common-direction component",(D1[j]@a)@(A1@a)/np.dot(A1@a,A1@a),
          "orthogonal component",np.linalg.norm(D1[j]-np.outer(D1[j]@a,a)))
print("\nCandidate5 row edit decomposition in span of source row mean and row:")
m=A2.mean(axis=0)
for c in range(12):
    basis=np.column_stack([m,A2[c],np.r_[np.zeros(128),1.]])
    coef=np.linalg.lstsq(basis,D2[5,c],rcond=None)[0]
    print(c,coef,"residual",np.linalg.norm(basis@coef-D2[5,c]))
print("\nLinear weight-product class row norms and within-group contrasts:")
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
products=[]
for j in [-1]+list(range(10)):
    B1=A1 if j==-1 else A1+D1[j]; B2=A2 if j==-1 else A2+D2[j]
    L=B2[:,:-1]@B1
    products.append(L)
    print(j,"row means",L[:,:-1].mean(axis=1))
    print("contrast group norms",[np.linalg.norm(L[g]-L[g].mean(axis=0)) for g in groups])
np.save("/work/weight_products.npy",products)
