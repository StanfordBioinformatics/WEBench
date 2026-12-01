# WHY: Analyze weight-sign certificates on g >= 0 and class-contrast coefficients of rank-one edits, without evaluating any input.
import numpy as np
H=np.load("/work/heads.npz");R=np.load("/work/reference.npz")
A,B,As,Bs,D1,D2=[H[k] for k in ["A","B","As","Bs","D1","D2"]]
AH,BH,C=R["AH"],R["BH"],R["C"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for name,a in [("source",A),("reference",AH)]+[(str(j),As[j]) for j in range(10)]:
    pos=np.where(np.all(a>=0,axis=1))[0]
    neg=np.where(np.all(a<=0,axis=1))[0]
    print("guaranteed active/inactive",name,pos,neg)
u,s,v=np.linalg.svd(D1[3],full_matrices=False)
u=u[:,0]*np.sign(v[0].sum())
print("rank-one edit's full-linear class-contrast coefficients:")
for name,b in [("source",B),("reference",BH),("0/3",Bs[0]),("8",Bs[8])]:
    print(name,C@b[:,:-1]@u)
    terms=(C@b[:,:-1])*u[None,:]
    print("  term positive sums",np.sum(np.maximum(terms,0),axis=1))
    print("  term negative sums",np.sum(np.minimum(terms,0),axis=1))
for j in range(10):
    # Remove positive per-neuron scaling freedom before tensor comparisons.
    aa=As[j];bb=C@Bs[j]
    an=np.linalg.norm(aa,axis=1); hn=np.linalg.norm(AH,axis=1)
    ac=aa/an[:,None]; hc=AH/hn[:,None]
    bc=bb[:,:-1]*an[None,:]; bhr=(C@BH)[:,:-1]*hn[None,:]
    print("canonical distances",j,np.linalg.norm(ac-hc),np.linalg.norm(bc-bhr),
          "weighted angular error",np.sum(np.sum(bhr*bhr,axis=0)*np.sum((ac-hc)**2,axis=1)))
