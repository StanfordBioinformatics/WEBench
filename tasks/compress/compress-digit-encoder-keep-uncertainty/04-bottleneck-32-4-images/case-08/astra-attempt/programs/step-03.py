# WHY: Construct rank-32 candidates by minimizing explicit weight-product errors, not behavioral errors.
import numpy as np
z=np.load('/work/source_arrays.npz')
A,M,L,D2,X=[z[k] for k in ['W','M','L','D2','X_cal']]
mu=X.mean(0)
S=(X-mu).T@(X-mu)/(len(X)-1)
B=D2@D2.T
C=np.outer(mu,mu)+0.2*S+0.8*np.trace(S)*B/np.trace(B)
C+=0.005*np.trace(S)/64*np.eye(64)
H=np.vstack((M,L))
G=H.T@H
G=G+np.diag(np.diag(G))
def roots(T):
    s,Q=np.linalg.eigh(T)
    return (Q*np.sqrt(s))@Q.T,(Q/np.sqrt(s))@Q.T
Cs,Ci=roots(C)
for name,P in [('input_metric',np.eye(128)),('head_metric',G)]:
    Ps,Pi=roots(P)
    u,s,v=np.linalg.svd(Ps@A@Cs,full_matrices=False)
    U=(Pi@u[:,:32])*np.sqrt(s[:32])
    V=(np.sqrt(s[:32])[:,None]*v[:32])@Ci
    np.savez('/work/'+name+'.npz',U=U.astype(np.float64),V=V.astype(np.float64))
    print(name, 'metric tail fraction',np.sum(s[32:]**2)/np.sum(s**2),
          'factor max',max(abs(U).max(),abs(V).max()))
np.savez('/work/design_metrics.npz',C=C,G=G)
for name in ['baseline','input_metric','head_metric']:
    t=np.load('/work/'+name+'.npz')
    E=A-t['U']@t['V']
    print(name,'weight residual',np.linalg.norm(E),
          'input metric residual',np.linalg.norm(E@Cs),
          'joint metric residual',np.linalg.norm(roots(G)[0]@E@Cs))
