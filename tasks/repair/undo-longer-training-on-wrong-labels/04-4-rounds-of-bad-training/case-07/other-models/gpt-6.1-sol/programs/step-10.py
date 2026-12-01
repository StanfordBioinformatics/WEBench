# WHY: Optimize a two-parameter, rank-at-most-eight weight-Gram repair model using weights only.
import numpy as np
from scipy.optimize import minimize
D=np.load('/work/original.npz'); mods=np.load('/work/algebraic_models.npz')
A=D['fc1_w']; B=mods['mild']; M=D['mislabel_matrix']
u,s,v=np.linalg.svd(A,full_matrices=False)
C=D['conv6_w'].reshape(128,-1)
Gn=(C/np.linalg.norm(C,axis=1,keepdims=True))@(C/np.linalg.norm(C,axis=1,keepdims=True)).T
Gr=C@C.T; Gr=Gr/(np.trace(Gr)/128)
P=np.zeros((12,12))
for group in [[0,5,6,9],[3,4,8,11]]:
    P[np.ix_(group,group)]=np.eye(4)-np.ones((4,4))/4
Bs=(B-B.mean(0))@u[:,:8]@u[:,:8].T
Gfine=Bs.T@P@Bs
K=Bs.T@(M.T-np.eye(12))@Bs
Kcoarse=K+Gfine
Df=Gfine@A
Dc=Kcoarse@A
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print('Df,Dc norms',np.linalg.norm(Df),np.linalg.norm(Dc),'dot',np.sum(Df*Dc),'ranks',np.linalg.matrix_rank(Df),np.linalg.matrix_rank(Dc))
print('ones-direction G normalized/raw; A energy',np.ones(128)@Gn@np.ones(128)/128,np.ones(128)@Gr@np.ones(128)/128,np.linalg.norm(A@np.ones(128))**2/128)
def metrics(Ar,G):
    H=Ar.T@Ar
    cosine=np.sum(H*G)/np.linalg.norm(H)/np.linalg.norm(G)
    ev,Q=np.linalg.eigh(G); Q=Q[:,np.argsort(ev)[::-1]][:,:9]
    J=Q.T@H@Q
    off=np.linalg.norm(J-np.diag(np.diag(J)))/np.linalg.norm(J)
    xx=np.column_stack((G.reshape(-1),np.eye(128).reshape(-1)))
    ab=np.linalg.lstsq(xx,H.reshape(-1),rcond=None)[0]
    resid=np.linalg.norm(H-ab[0]*G-ab[1]*np.eye(128))/np.linalg.norm(H)
    comm=np.linalg.norm(H@G-G@H)/np.linalg.norm(H)/np.linalg.norm(G)
    return np.array([cosine,off,resid,comm])
for Gname,G in [('norm',Gn),('raw',Gr)]:
    print('\n',Gname,'baseline',metrics(A,G))
    for metidx in [0,1,2,3]:
        for reg in [0,.1,1.0]:
            def loss(p):
                Ar=A+p[0]*Df-p[1]*Dc
                z=metrics(Ar,G)[metidx]
                if metidx==0: z=1-z
                return z+reg*np.linalg.norm(Ar-A)**2/np.linalg.norm(A)**2
            r=minimize(loss,[.15,.15],bounds=[(0,1.5),(0,.8)],method='L-BFGS-B')
            Ar=A+r.x[0]*Df-r.x[1]*Dc
            print('metric',metidx,'reg',reg,'params',r.x,'edit norm',np.linalg.norm(Ar-A),'metrics',metrics(Ar,G))
np.savez('/work/rewind_directions.npz',Df=Df,Dc=Dc,Gfine=Gfine,Kcoarse=Kcoarse,Bs=Bs)
