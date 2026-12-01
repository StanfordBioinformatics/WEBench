# WHY: Compare folded-bias consistency after accounting for padding coverage and spatial kernel structure.
import numpy as np
z=np.load('/work/original.npz');d=np.load('/work/weight_diag.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
sizes={2:32,3:16,4:8,5:8,6:8}
for l in [2,3,4,5,6]:
    u=z[f'conv{l}_w']; b=z[f'conv{l}_b']; n=sizes[l]
    kh,kw=u.shape[2:]; dil=2 if l==3 else 1
    coverh=1-np.abs((np.arange(kh)-kh//2)*dil)/n
    coverw=1-np.abs((np.arange(kw)-kw//2)*dil)/n
    cover=np.outer(coverh,coverw).ravel()
    spatial=u.sum(1).reshape(u.shape[0],-1)
    s=spatial@cover
    X=np.c_[s,np.ones(len(b))]
    c=np.linalg.lstsq(X,-b,rcond=None)[0]; r=b+X@c
    print("layer",l,"coverage scalar/constant",c,"residual std",r.std(),"corr",np.corrcoef(s,b)[0,1])
    if l==5:
        print("conv5 class projection of coverage residual",d['T']@r)
    # Fit one coefficient per position (a relationship among weight tensors).
    X=np.c_[spatial,np.ones(len(b))]
    c=np.linalg.lstsq(X,-b,rcond=None)[0]; r=b+X@c
    print(" spatial coefficients",c,"residual std",r.std())
    if l==5:
        print("conv5 spatial residual class projections",d['T']@r)
        for m in [.5,.6,.7,.8,.9]:
            print(" coverage coef",m,"projections",d['T']@(b+m*s))
# Align bias against each input-channel sum vector with regularization toward a constant.
for l in [4,5,6]:
    u=z[f'conv{l}_w'];b=z[f'conv{l}_b']
    n=sizes[l];kh,kw=u.shape[2:]
    cover=np.outer(1-np.abs(np.arange(kh)-kh//2)/n,1-np.abs(np.arange(kw)-kw//2)/n)
    M=np.einsum('oihw,hw->oi',u,cover)
    if l==4:
        MM=np.zeros((96,96))
        for group in range(4): MM[group*24:(group+1)*24,group*24:(group+1)*24]=M[group*24:(group+1)*24]
        M=MM
    for reg in [.1,1.,10.]:
        # Separate common coefficient from centered per-channel departures.
        P=np.eye(M.shape[1])-np.ones((M.shape[1],M.shape[1]))/M.shape[1]
        X=np.c_[M,np.ones(len(b))]
        R=np.zeros((X.shape[1],X.shape[1])); R[:-1,:-1]=reg*P
        c=np.linalg.solve(X.T@X+R+1e-9*np.eye(X.shape[1]),-X.T@b)
        r=b+X@c
        print("channel regularity",l,reg,"coef mean/std",c[:-1].mean(),c[:-1].std(),"resid",r.std())
        if l==5: print(" class projection",d['T']@r)
