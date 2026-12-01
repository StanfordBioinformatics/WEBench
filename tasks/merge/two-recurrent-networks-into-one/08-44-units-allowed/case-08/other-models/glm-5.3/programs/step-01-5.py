import numpy as np
for net in 'AB':
    Wh=np.asarray(W[net+'_W_hh']); V=np.asarray(W[net+'_V'])
    U,S,Vt=np.linalg.svd(Wh)
    tol=1e-10*max(Wh.shape)
    r=np.sum(S>tol*S[0])
    print(net,'W_hh exact-ish rank',r)
    print('sv',np.round(S[:20],8))
    # row space of V relative to row space of Wh
    # Wh row space = span of rows of Wh = right singular vectors Vt[:r]
    Q=Vt[:r].T  # 64 x r
    # project V rows onto Q
    Vp=Q@(Q.T@V.T)  # r x 4
    resid=V.T-Vp
    print('V rows residual rel fro', np.linalg.norm(resid)/np.linalg.norm(V.T))
    # also check V against column space of W_ih-derived maps etc later
