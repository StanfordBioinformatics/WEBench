# WHY: Measure the spectral structure of the required semantic weight contrasts and their nuisance overlap.
import numpy as np
d = np.load('/work/head_inspection.npz')
F,b,A,a = [d[k] for k in ('F','b','A','a')]
z = np.load('/work/head_geometry.npz')
Y,M,D,s,vh = [z[k] for k in ('Y','M','D','s','vh')]
F0=F-F.mean(0)
C=np.zeros((3,20))
C[0,:6]=1/6
C[0,6:]=-1/14
C[1,[4,5]]=1/2
C[1,[0,1,2,3]]=-1/4
C[2,[10,11,12,13,14,16,17,19]]=1/8
C[2,[6,7,8,9,15,18]]=-1/6
Q=C@F0
E=(Q@vh.T)**2
print("Contrast norms [species,cat-coat,dog-coat]:",np.linalg.norm(Q,axis=1))
print("Fraction of each contrast's energy by output-weight singular direction:")
print(np.round((E/E.sum(1,keepdims=True)).T,4))
U,SA,VA=np.linalg.svd(A,full_matrices=False)
for n in [4,8,12,16,20,32,64]:
    print("fraction in fc1 left top",n,
          np.sum((Q@U[:,:n])**2,axis=1)/np.sum(Q**2,axis=1))
sd=np.linalg.svd(D,compute_uv=False)[:16]
print("within-group nonzero squared singular median",np.median(sd**2),
      "mean",np.mean(sd**2))
print("Contrast Gram:\n",Q@Q.T)
for lam in [0.0, 0.25, 0.5, 1.0, 2.0]:
    if lam==0:
        P=np.eye(128)-np.linalg.pinv(D)@D
    else:
        P=np.eye(128)-D.T@np.linalg.solve(D@D.T+lam*np.eye(20),D)
    R=Q@P
    print("nuisance-filter ridge",lam,
          "retained norms",np.linalg.norm(R,axis=1)/np.linalg.norm(Q,axis=1),
          "cos to original", np.sum(R*Q,axis=1)/np.linalg.norm(R,axis=1)/np.linalg.norm(Q,axis=1),
          "within-group weight overlap",np.linalg.norm(R@D.T,axis=1))
print("Head bias contrast:",C@b)
np.savez('/work/semantic_geometry.npz',C=C,Q=Q)
