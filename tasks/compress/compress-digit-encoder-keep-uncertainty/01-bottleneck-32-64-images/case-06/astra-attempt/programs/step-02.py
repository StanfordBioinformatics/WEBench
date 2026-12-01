# WHY: Construct fixed rank-32 candidates from weight-only quadratic objectives and input summary statistics.
import numpy as np
from scipy.linalg import null_space
from pathlib import Path
S=np.load('/work/source_arrays.npz')
T=np.load('/work/input_summary.npz')
A=S['W']; M=S['M']; L=S['L']
m=T['mean']; cov=T['covariance']
out=Path('/work/candidates'); out.mkdir(exist_ok=True)
def roots(B):
    ev,Q=np.linalg.eigh((B+B.T)/2)
    ev=np.maximum(ev,1e-12)
    return (Q*np.sqrt(ev))@Q.T, (Q/np.sqrt(ev))@Q.T
def make_metric(c=.5, ratio=1.):
    Q=M.T@M+ratio*(L.T@L)
    G=c*Q+(1-c)*np.diag(np.diag(Q))
    G+=1e-5*np.trace(G)/128*np.eye(128)
    return G
def input_metric(shrink):
    return np.outer(m,m)+(1-shrink)*cov+shrink*np.diag(np.diag(cov))+1e-3*np.eye(64)
def weighted(A,C,G,r):
    Ch,Ci=roots(C); Gh,Gi=roots(G)
    u,s,v=np.linalg.svd(Gh@A@Ch,full_matrices=False)
    return (Gi@u[:,:r])*np.sqrt(s[:r]), np.sqrt(s[:r,None])*(v[:r]@Ci)
specs=[
 ('euclidean',np.eye(64),np.eye(128)),
 ('moment',input_metric(.15),np.eye(128)),
 ('diagonal',input_metric(.15),make_metric(0.,1.)),
 ('balanced',input_metric(.15),make_metric(.5,1.)),
 ('robust',input_metric(.40),make_metric(.5,1.)),
 ('correlated',input_metric(.15),make_metric(.8,1.)),
 ('variance',input_metric(.15),make_metric(.5,4.)),
 ('empirical',input_metric(0.),make_metric(.5,1.)),
]
factors={}
for name,C,G in specs:
    factors[name]=weighted(A,C,G,32)
# The ninth design preserves W times the supplied mean exactly.
q=m/np.linalg.norm(m)
B=null_space(q[None,:])
C=input_metric(.15); G=make_metric(.5,1.)
Ur,Vr=weighted(A@B,B.T@C@B,G,31)
factors['mean_exact']=(np.column_stack((A@q,Ur)),np.vstack((q,Vr@B.T)))
commonG=make_metric(.5,1.)
for name,(U,V) in factors.items():
    U=np.asarray(U,dtype=np.float64); V=np.asarray(V,dtype=np.float64)
    np.savez(out/(name+'.npz'),U=U,V=V)
    E=A-U@V
    empirical=float(np.trace(commonG@E@T['second_moment']@E.T))
    robust=float(np.trace(commonG@E@input_metric(.40)@E.T))
    print(name, 'weight residual',np.linalg.norm(E),
          'head-weighted moment residual', empirical,
          'head-weighted robust residual',robust,
          'mean residual',np.linalg.norm(E@m))
np.savez('/work/answer.npz',**dict(np.load(out/'balanced.npz')))
X=S['X_cal']
for i in range(4):
    np.save('/work/cal%d.npy'%i,X[16*i:16*(i+1)])
print('All nine candidates are built and frozen before any behavioral evaluation.')
print('Work files:',[str(p) for p in Path('/work').iterdir()])
