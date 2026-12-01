# WHY: Measure class-group row-mean imbalance and verify exact strength, bias, and row-mixing relationships.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=(z[k] for k in ["A","B","D1","D2"])
np.set_printoptions(precision=6,suppress=True,linewidth=180)
groups=[[0,5,7,10],[6,1,2,11],[8,3,4,9]]
def advantages(C):
    m=C[:,:128].mean(1)
    return np.array([m[g[0]]-m[g[1:]].mean() for g in groups])
src=advantages(B)
print("Source merged-label row-mean advantages [cats, bulldogs, hounds]:",src)
for j in range(10):
    adv=advantages(B+D2[j])
    print(j,"advantages",adv,"fractions of source",adv/src)

base4=D2[4].copy()
base4[[3,4,8,9]]*=1.25
Cbase=B+base4
perm=np.arange(12)
for a,b in [(1,8),(4,9),(5,7)]:
    perm[a],perm[b]=perm[b],perm[a]
Pdiff=Cbase[perm]-Cbase
alpha=np.sum(((B+D2[7])-Cbase)*Pdiff)/np.sum(Pdiff**2)
print("\nCandidate7 row mix fraction:",alpha)
print("Residual after hound strength increase and row mixing:",np.linalg.norm(B+D2[7]-(Cbase+alpha*Pdiff)))

base5=D2[5].copy()
base5[[1,3,6],-1]+=1.2
scaled5=base5.copy()
scaled5[[1,2,3,4,6,8,9,11]]*=0.28125
print("\nCandidate9 residual from candidate5 with bias penalties removed and dog updates scaled:",np.linalg.norm(D2[9]-scaled5))
print("Candidate5 bias penalties:",D2[5,:,-1]-base5[:,-1])

print("\nFc2 edit residual outside the source-row span plus constant weight direction:")
basis=np.vstack([B[:,:128],np.ones(128)])
for j in range(10):
    coef=np.linalg.lstsq(basis.T,D2[j,:,:128].T,rcond=None)[0].T
    res=np.linalg.norm(D2[j,:,:128]-coef@basis)
    print(j,res,"fraction",res/np.linalg.norm(D2[j,:,:128]))
