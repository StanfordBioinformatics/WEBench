# WHY: Build analytically specified weight-only alternatives; no outputs or activations enter these objectives.
import numpy as np
z=np.load('/work/source_arrays.npz')
A,b,M,L,D1,D2,X=[z[k] for k in ['W','b','M','L','D1','D2','X_cal']]
old=np.load('/work/design_metrics.npz')
C=old['C']
mu=X.mean(0)
S=(X-mu).T@(X-mu)/(len(X)-1)
B=(D2*np.sum(D1**2,axis=1))@D2.T
T=(D2@D1)@(D2@D1).T
Cchain=np.outer(mu,mu)+0.2*S+0.8*np.trace(S)*(0.5*B/np.trace(B)+0.5*T/np.trace(T))
Cchain+=0.005*np.trace(S)/64*np.eye(64)
# Relative local-KL sensitivities: mean <= exp(6), logvar derivative <= 4.
F=M.T@M+(8/np.exp(6))*L.T@L
Gind=F+np.diag(np.diag(F))
def correlated_metric(Cin):
    Q=A@Cin@A.T+np.outer(b,b)
    r=np.sqrt(np.diag(Q))
    cosine=np.clip(Q/np.outer(r,r),-1,1)
    kernel=1+(2/np.pi)*np.arcsin(cosine)
    G=F*kernel
    return G+1e-7*np.trace(G)/128*np.eye(128)
def roots(T):
    s,Q=np.linalg.eigh((T+T.T)/2)
    return (Q*np.sqrt(s))@Q.T,(Q/np.sqrt(s))@Q.T
designs=[
    ('robust_head',C,Gind),
    ('correlated_head',C,correlated_metric(C)),
    ('decoder_chain',Cchain,correlated_metric(Cchain))
]
for name,Ci,Gi in designs:
    cr,cinv=roots(Ci)
    gr,ginv=roots(Gi)
    u,s,v=np.linalg.svd(gr@A@cr,full_matrices=False)
    U=(ginv@u[:,:32])*np.sqrt(s[:32])
    V=(np.sqrt(s[:32])[:,None]*v[:32])@cinv
    np.savez('/work/'+name+'.npz',U=U,V=V)
    np.savez('/work/'+name+'_metric.npz',C=Ci,G=Gi)
    print(name,'weighted tail fraction',np.sum(s[32:]**2)/np.sum(s**2),
          'weight residual',np.linalg.norm(A-U@V),
          'metric condition',np.linalg.cond(Gi))
