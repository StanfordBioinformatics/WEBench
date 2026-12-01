# WHY: Separate class-aligned and orthogonal components of the conv4 parameter discrepancy.
import numpy as np
z=np.load('/work/weights.npz'); dirs=np.load('/work/directions.npz')
b=z['conv4_b']; s=z['conv4_w'].sum((1,2,3))
for name in ['center_linear','center_guided','center_guided4','poscenter_guided','poscenter_guided4']:
    P=dirs[name]-dirs[name].mean(0)
    P/=np.linalg.norm(P,axis=1,keepdims=True)
    U,S,V=np.linalg.svd(P,full_matrices=False)
    V=V[S>1e-6]
    R=np.eye(96)-V.T@V
    mu=-s@R@b/(s@R@s)
    print('\n',name,'orthogonal balance slope',mu,
          'fraction b in span',np.linalg.norm(b-R@b)/np.linalg.norm(b),
          'fraction sums in span',np.linalg.norm(s-R@s)/np.linalg.norm(s))
    for m in [mu,.4,.5]:
        e=b+m*s
        for ridge in [.1,1.0]:
            coef=np.linalg.solve(P@P.T+ridge*np.eye(16),P@e)
            print('scale',round(m,3),'ridge',ridge,'coefficients',np.round(coef,3),'lowest',np.argsort(coef)[:5])
