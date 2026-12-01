# WHY: Compare nested within-species weight subspaces and derive conditional, regularized contrast directions.
import numpy as np
d=np.load('/work/head_inspection.npz')
F,b,A,a=[d[k] for k in ('F','b','A','a')]
z=np.load('/work/head_geometry.npz')
Y,M,D=[z[k] for k in ('Y','M','D')]
C=np.load('/work/semantic_geometry.npz')['C']
F0=F-F.mean(0)
Q=C@F0
cat=np.arange(6); dog=np.arange(6,20)
Ds=F0.copy()
Ds[cat]-=F0[cat].mean(0)
Ds[dog]-=F0[dog].mean(0)
Dcs=[Ds,D[cat],D[dog]]
U=np.linalg.svd(A,full_matrices=False)[0]
for k,Dk in enumerate(Dcs):
    sv=np.linalg.svd(Dk,compute_uv=False)
    sv=sv[sv>1e-10]
    lam=float(np.mean(sv**2))
    print("contrast",k,"rank",len(sv),"mean squared nuisance singular value",lam,
          "singular values",sv)
    for mult in [0.5,1.,2.,4.]:
        lam1=mult*lam
        r=Q[k]-Q[k]@Dk.T@np.linalg.solve(Dk@Dk.T+lam1*np.eye(len(Dk)),Dk)
        cos=np.dot(r,Q[k])/np.linalg.norm(r)/np.linalg.norm(Q[k])
        align=np.sum((r@U[:,:8])**2)/(r@r)
        print(" ridge multiple",mult,"cos",cos,"norm ratio",np.linalg.norm(r)/np.linalg.norm(Q[k]),
              "fc1-top8 energy fraction",align,
              "nuisance overlap ratio",np.linalg.norm(r@Dk.T)/np.linalg.norm(Q[k]@Dk.T))
np.savez('/work/nested_nuisance.npz',Ds=Ds,Dc=D[cat],Dd=D[dog])
