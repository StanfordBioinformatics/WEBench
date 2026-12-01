# WHY: Characterize candidate families using subspaces, affine weight fits, and class-balance statistics only.
import numpy as np
from scipy.stats import kurtosis
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
ref=np.load('/work/reference.npz');R1=ref['R1'];R2=ref['R2']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Candidate2 from candidate5 FC2 nonbias")
X=np.column_stack([D2[5,:,:-1].ravel(),B[:,:-1].ravel(),np.ones(12*128)])
coef=np.linalg.lstsq(X,D2[2,:,:-1].ravel(),rcond=None)[0]
e=(D2[2,:,:-1].ravel()-X@coef).reshape(12,128)
print("coeff delta5/source/constant",coef,"residual norm",np.linalg.norm(e))
print("residual row means",e.mean(1),"row std",e.std(1),"kurtosis",kurtosis(e.ravel()))
print("residual svals",np.linalg.svd(e,compute_uv=False))
for j,k in [(2,5),(4,5),(7,6),(4,6)]:
    u,s,v=np.linalg.svd(D1[k],full_matrices=False);u=u[:,:12];v=v[:12]
    p=u@u.T@D1[j]@v.T@v
    print("\nD1 projected",j,"on",k,"captured",np.linalg.norm(p)/np.linalg.norm(D1[j]))
    u2,s2,v2=np.linalg.svd(D1[j],full_matrices=False)
    print("left subspace angles cos",np.linalg.svd(u.T@u2[:,:12],compute_uv=False))
    print("right subspace angles cos",np.linalg.svd(v@v2[:12].T,compute_uv=False))
print("\nFC1/FC2 balancing statistics")
for name,C,E in [('src',A,B),('ref',A+R1,B+R2)]+[(str(j),A+D1[j],B+D2[j]) for j in range(10)]:
    print(name,"A rowmean norm",np.linalg.norm(C[:,:-1].mean(1)),"A colmean norm",np.linalg.norm(C[:,:-1].mean(0)),
          "B class rowmean std",E[:,:-1].mean(1).std(),
          "B mean norm",np.linalg.norm(E[:,:-1].mean(0)),
          "bias center norm",np.linalg.norm(E[:,-1]-E[:,-1].mean()))
print("\nFC1 class-sensitive row alignment measures")
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
for name,C,E in [('src',A,B),('ref',A+R1,B+R2)]+[(str(j),A+D1[j],B+D2[j]) for j in range(10)]:
    # These are products of weight tensors, not evaluations on inputs.
    T=(E[:,:-1]-E[:,:-1].mean(0))@C[:,:-1]
    means=T.mean(1)
    print(name, "BA centered rowmean",means,"BA norm",np.linalg.norm(T))
