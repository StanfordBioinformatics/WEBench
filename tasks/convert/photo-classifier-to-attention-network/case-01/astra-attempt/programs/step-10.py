# WHY: Refine weight-only bias equations using exact convolution boundary multiplicities.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/source_weights.npz')
old=np.load('/work/centers.npz')
spec={2:(32,32,2,2,1,1),3:(16,16,1,1,2,2),
      4:(8,8,1,1,1,1),5:(8,8,1,1,1,1),6:(8,8,1,1,1,1)}
new={}; avgmat={}
for j in range(1,6):
    i=j+1; weights=w[f'conv{i}_w']; kh,kw=weights.shape[2:]
    nr,nc,sr,sc,dr,dc=spec[i]
    prowr=np.arange(0,nr,sr); prowc=np.arange(0,nc,sc)
    fr=np.array([np.mean((prowr+(k-kh//2)*dr>=0)&(prowr+(k-kh//2)*dr<nr)) for k in range(kh)])
    fc=np.array([np.mean((prowc+(k-kw//2)*dc>=0)&(prowc+(k-kw//2)*dc<nc)) for k in range(kw)])
    A=np.einsum('oijk,j,k->oi',weights,fr,fc)
    if i==4:
        B=np.zeros((96,96))
        for g in range(4): B[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
        A=B
    b=w[f'conv{i}_b']; prior=.8 if j in (3,4) else .4
    reg=.15*np.mean(np.sum(A*A,axis=0))
    sol=lsq_linear(np.vstack([A,np.sqrt(reg)*np.eye(A.shape[1])]),
                  np.r_[-b,np.full(A.shape[1],np.sqrt(reg)*prior)],
                  bounds=(.03,4),tol=1e-12)
    new[f'c{j}']=sol.x; avgmat[f'A{i}']=A
    print(j,'old/new mean',old[f'c{j}'].mean(),sol.x.mean(),
          'bias equation RMS',np.linalg.norm(A@sol.x+b)/np.sqrt(len(b)))
np.savez('/work/centers_finite.npz',**new)
np.savez('/work/finite_dc.npz',**avgmat)
