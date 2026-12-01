# WHY: Recover algebraic mechanisms behind edits using projections and least squares between weight tensors only.
import numpy as np
z=np.load('/work/head_analysis.npz')
A1,A2,D1,D2=[z[k] for k in ['A1','A2','D1','D2']]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in [0,1,3,9]:
    U,S,V=np.linalg.svd(D1[j],full_matrices=False)
    rownorm=np.linalg.norm(D1[j],axis=1)
    colnorm=np.linalg.norm(D1[j],axis=0)
    print("\nFAMILY",j)
    print("zero-edited row indices",np.where(rownorm<1e-10)[0])
    print("colnorm minmax",colnorm.min(),colnorm.max())
    print("fc1 edit rank1 left ranges",U[:,0].min(),U[:,0].max(),"positive fraction",np.mean(U[:,0]>0))
    print("fc1 edit rownorm quantiles",np.quantile(rownorm,[0,.1,.25,.5,.75,.9,1]))
    # Compare edit left subspace with the source class-contrast subspace.
    C=A2[:,:-1]-A2[:,:-1].mean(axis=0)
    Q=np.linalg.svd(C.T,full_matrices=False)[0][:,:11]
    print("fc1 edit fraction in source class-contrast left span",np.linalg.norm(Q.T@D1[j])/np.linalg.norm(D1[j]))
    print("fc2 sum across class rows norm",np.linalg.norm(D2[j].sum(0)),"total norm",np.linalg.norm(D2[j]))
    print("fc2 class-row edit norms",np.linalg.norm(D2[j],axis=1))
    print("fc2 nonzero col count",np.sum(np.linalg.norm(D2[j],axis=0)>1e-10))
# Restore the common C-family second-layer edit before row mixing or bias damage.
baseD=D2[3].copy()
baseD[[2,7,8,10]]*=1.6/.93
base=A2+baseD
print("\nCandidate7 row mixing relative to unmodified C-family base")
for row in range(12):
    delta=A2[row]+D2[7,row]-base[row]
    if np.linalg.norm(delta)<1e-8: continue
    best=None
    for other in range(12):
        if other==row: continue
        direction=base[other]-base[row]
        alpha=direction@delta/(direction@direction)
        residual=np.linalg.norm(delta-alpha*direction)
        if best is None or residual<best[0]:
            best=(residual,other,alpha)
    print(row,best)
np.savez('/work/families.npz',
         FA1=D1[0]/.47,FA2=D2[0]/1.6,
         FB1=D1[9]/1.05,FB2=D2[9]/1.05,
         FC1=D1[3]/1.6,FC2=baseD/1.6)
