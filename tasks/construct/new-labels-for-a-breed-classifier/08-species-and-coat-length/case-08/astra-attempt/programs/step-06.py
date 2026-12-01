# WHY: Check weight-level consistency of the spherical shift and summarize within-group covariance scales.
import numpy as np
d=np.load('/work/head_inspection.npz')
F,b,A,a=[d[k] for k in ('F','b','A','a')]
z=np.load('/work/head_geometry.npz')
Y,M,D=[z[k] for k in ('Y','M','D')]
q=np.load('/work/spherical_geometry.npz')['q']
F0=F-F.mean(0)
print("q correlation with incoming row sum:",np.corrcoef(q,A.sum(1))[0,1])
print("q correlation with incoming row norm:",np.corrcoef(q,np.linalg.norm(A,axis=1))[0,1])
print("Largest q entries: unit, q, fc1 row sum, fc1 row norm, fc1 bias")
ix=np.argsort(q)[-12:][::-1]
print(np.column_stack([ix,q[ix],A.sum(1)[ix],np.linalg.norm(A,axis=1)[ix],a[ix]]))
# These are covariances of supplied weight rows, not of activations.
within=D.T@D/20
between=M.T@np.diag(Y.sum(1)/20)@M
print("Within-weight covariance trace:",np.trace(within))
print("Between-weight covariance trace:",np.trace(between))
print("Nonzero within-weight covariance eigenvalues:",np.linalg.eigvalsh(within)[-16:])
for alpha in [2.,4.,6.,8.]:
    P=np.linalg.solve(np.eye(128)+alpha*within,np.eye(128))
    N=M@P
    print("Regularization scale",alpha,"mean-direction cosines",
          np.sum(N*M,axis=1)/np.linalg.norm(N,axis=1)/np.linalg.norm(M,axis=1))
print("q dot centered source rows range:",(F0@q).min(),(F0@q).max())
print("q squared norm:",q@q)
