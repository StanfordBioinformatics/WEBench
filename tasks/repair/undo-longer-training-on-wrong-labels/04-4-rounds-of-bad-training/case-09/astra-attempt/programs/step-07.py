# WHY: Fit weight-distribution offsets and inspect inverse-label-mixing using matrix geometry only.
import numpy as np
from scipy.optimize import linprog
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
N=[0,1,3,6]; S=[2,5,7,9,10,11]; T=[4,8]
M=D['mislabel_matrix']
r=A.mean(1)
d=B[T].mean(0)-B[S].mean(0); d-=d.mean()
A0=A-.10*d[:,None]; r0=A0.mean(1)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
# Quantile regression over entries of the weight matrix, not examples.
# Group-specific slopes permit measuring distribution shifts without a forward pass.
def qreg(r,tau):
    Z=np.zeros((12*128,6)); y=B.ravel()
    for row in range(12):
        k=0 if row in N else (1 if row in S else 2)
        Z[row*128:(row+1)*128,2*k]=1
        Z[row*128:(row+1)*128,2*k+1]=r
    from scipy.sparse import eye, hstack, csr_matrix
    eq=hstack([csr_matrix(Z),eye(len(y)), -eye(len(y))],format='csr')
    c=np.r_[np.zeros(6),np.full(len(y),tau),np.full(len(y),1-tau)]
    res=linprog(c,A_eq=eq,b_eq=y,bounds=[(None,None)]*6+[(0,None)]*(2*len(y)),method='highs')
    return res.x[:6].reshape(3,2)
for nm,rv in [('source r',r),('corrected r',r0)]:
    print(nm)
    for tau in [.75,.85,.9,.925,.95]:
        v=qreg(rv,tau)
        print(tau,'N,S,T',v,'S correction',v[0]-v[1],'T correction',v[0]-v[2])
F=D['conv6_w'].reshape(128,-1); Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
Q=Fn@Fn.T; eig,V=np.linalg.eigh(Q); ix=np.argsort(eig)[::-1]; eig=eig[ix]; V=V[:,ix]
qtargets={}
for p in [1,1.5,2]:
    qtargets[p]=(V[:,:11]*np.maximum(eig[:11]-0.6,0)**p)@V[:,:11].T
def metrics(Ax,Bx):
    C=(Bx-Bx.mean(0))@Ax
    Z=C.T@C
    ang=[]
    for Qx in qtargets.values():
        ang.append(np.sum(Z*Qx)/np.linalg.norm(Z)/np.linalg.norm(Qx))
    Zb=V[:,:11].T@Z@V[:,:11]
    off=Zb-np.diag(np.diag(Zb))
    return ang, np.linalg.norm(off)/np.linalg.norm(Zb)
for alpha_r in [0,.5,1.]:
    B0=B.copy(); B0[S]+=.035+alpha_r*r; B0[T]-=.015+alpha_r*r
    print('B mean offsets .035/-.015, r-slope',alpha_r)
    for t in [0,.05,.1,.15,.2,.3]:
        # Undo an idealized label-transfer map; this is a stated weight transformation.
        R=np.linalg.inv((1-t)*np.eye(12)+t*M.T)
        Bx=R@(B0-B0.mean(0))
        print('mix',t,'metrics raw A',metrics(A,Bx),'corrected A',metrics(A0,Bx))
