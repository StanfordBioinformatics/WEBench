exec(open('/work/temporal_helpers.py').read())
from scipy.linalg import eigh
original=C0.copy();B=z['W2'];B0=ini['W2'];R=np.linalg.pinv(B)@B0
R=R/np.sqrt(np.outer(np.diag(B0.T@B0),np.diag(B0.T@B0)));R-=np.diag(np.diag(R));R=R/np.sqrt(np.mean(R**2))*.1
def sym_predict(tr, modes, joint, reg, psd, mix):
    X0=np.einsum('jk,kcf->jcf',np.eye(12)+mix*R,original)
    # Baseline trained exclusively on the selected intact rows.
    global C0
    C0=X0
    P=spectral(tr,.1,False,False,.5)
    groupch=[(0,1)] if joint else [(0,),(1,)]
    for ch in groupch:
        X=X0[:,ch,1:modes+1].reshape(12,-1)
        Y=C[:,ch,1:modes+1].reshape(12,-1)
        # Diagonal prior estimated from intact weights.
        gain=(X[tr]*Y[tr]).sum(axis=0)/(np.sum(X[tr]**2,axis=0)+.003)
        K0=np.diag(gain)
        F=X[tr].T@X[tr]
        eig,U=eigh(F)
        lam=reg*np.trace(F)/F.shape[0]
        H=X[tr].T@Y[tr]+Y[tr].T@X[tr]+2*lam*K0
        K=U@((U.T@H@U)/(eig[:,None]+eig[None,:]+2*lam))@U.T
        if psd:
            d,V=eigh(K);K=(V*np.maximum(d,0))@V.T
        P[:,ch,1:modes+1]=(X@K).reshape(12,len(ch),modes)
    return P
