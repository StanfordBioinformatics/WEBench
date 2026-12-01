# WHY: Decompose conv4 weights against weight-derived class outer products,
# separating correlated class directions without using outputs or activations.
import numpy as np
from scipy.linalg import block_diag
W=np.load("/work/source_weights.npz")
D=np.load("/work/directions.npz")
C=W["conv4_w"]
S=block_diag(*[a.sum((2,3)) for a in np.split(C,4)])
Ctr=block_diag(*[a[:,:,1,1] for a in np.split(C,4)])
mask=block_diag(*[np.ones((24,24)) for _ in range(4)])
P=W["conv3_w"].reshape(96,-1)
P=P/np.linalg.norm(P,axis=1,keepdims=True)
G=P@P.T
for dn in ["signed_plain","positive_plain","signed_poscenter","signed_pos"]:
    M=D[dn]
    for covn,cov in [("I",np.eye(96)),("G",G),("Ghalf",(G+np.eye(96))/2)]:
        Ts=np.einsum("jo,ji->joi",M,M@cov)*mask
        T=Ts.reshape(16,-1).T
        for bn in ["none","group","group_rowcol"]:
            nuisance=[]
            if bn!="none":
                for g in range(4):
                    z=np.zeros((96,96)); z[24*g:24*(g+1),24*g:24*(g+1)]=np.eye(24)
                    nuisance.append(z.ravel())
                    z=np.zeros((96,96)); z[24*g:24*(g+1),24*g:24*(g+1)]=1
                    nuisance.append(z.ravel())
            if bn=="group_rowcol":
                for i in range(96):
                    g=i//24
                    z=np.zeros((96,96)); z[i,24*g:24*(g+1)]=1
                    nuisance.append(z.ravel())
                    z=np.zeros((96,96)); z[24*g:24*(g+1),i]=1
                    nuisance.append(z.ravel())
            A=np.column_stack([T]+nuisance)
            sol=np.linalg.lstsq(A,np.column_stack([S.ravel(),Ctr.ravel()]),rcond=1e-9)[0][:16]
            print(dn,covn,bn,"S",np.round(sol[:,0],2),"bottom",np.argsort(sol[:,0])[:5])
            if covn=="I":
                print(" center",np.round(sol[:,1],2),"bottom",np.argsort(sol[:,1])[:5])
