# WHY: Fit only weight-to-weight algebraic relations among the denser candidate heads.
import numpy as np
np.set_printoptions(precision=7,suppress=True,linewidth=180)
F=np.load('/work/heads.npz')
A,B=F['A'],F['B']
for i,j in [(5,4),(5,2),(7,5),(7,4)]:
    X0=F[f'B{i}'];Y0=F[f'B{j}']
    print("\nB",i,"to",j)
    for r in range(12):
        X=np.column_stack([X0[r],B[r],np.ones(129),np.eye(129)[-1]])
        c=np.linalg.lstsq(X,Y0[r],rcond=None)[0]
        e=np.linalg.norm(Y0[r]-X@c)
        print(r,c,"residual",e)
for i,j in [(5,2),(3,0),(6,1)]:
    D0=F[f'A{i}']-A;D1=F[f'A{j}']-A
    u,s,v=np.linalg.svd(D0,full_matrices=False)
    k=1 if i in [3,6] else 12
    U=u[:,:k];V=v[:k]
    print("\nA",i,"to",j)
    print("source and delta scalar fit", np.linalg.lstsq(np.column_stack([A.ravel(),D0.ravel()]),D1.ravel(),rcond=None))
    print("delta difference spectrum",np.linalg.svd(D1-D0,compute_uv=False)[:25])
    print("difference projections left/right",np.linalg.norm(U.T@(D1-D0)),np.linalg.norm((D1-D0)@V.T))
    # Best weight-only scalar relation in the shared low-rank subspace.
    AP=A@V.T@V
    coeff=np.linalg.lstsq(np.column_stack([AP.ravel(),D0.ravel()]),D1.ravel(),rcond=None)[0]
    print("projected source and delta coefficients",coeff,
          "residual",np.linalg.norm(D1-coeff[0]*AP-coeff[1]*D0))
