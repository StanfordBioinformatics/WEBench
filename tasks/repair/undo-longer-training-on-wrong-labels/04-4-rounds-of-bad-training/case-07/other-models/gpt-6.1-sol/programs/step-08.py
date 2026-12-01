# WHY: Evaluate predeclared algebraic offset and low-rank rewind models using weight geometry only.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/original.npz')
A=D['fc1_w']; B=D['fc2_w']; b=D['fc2_b']; M=D['mislabel_matrix']
u,s,v=np.linalg.svd(A,full_matrices=False)
don=np.array([0,4,5,6,8,11]); hubs=np.array([3,9]); una=np.array([1,2,7,10])
m=A.mean(1)
contrast=B[hubs].mean(0)-B[don].mean(0)
qco=np.linalg.lstsq(np.column_stack((np.ones(128),m)),contrast,rcond=None)[0]
shapes={'flat':np.ones(128), 'linear_positive':np.maximum(0,qco[0]+qco[1]*m)}
shapes['mild']=0.5*shapes['flat']+0.5*shapes['linear_positive']/shapes['linear_positive'].mean()
C=D['conv6_w'].reshape(128,-1)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
G=C@C.T
ev,Q=np.linalg.eigh(G); Q=Q[:,np.argsort(ev)[::-1]]; ev=ev[::-1]
def metrics(Ax):
    H=Ax.T@Ax
    Hq=Q[:,:9].T@H@Q[:,:9]
    off=Hq-np.diag(np.diag(Hq))
    cos=np.sum(H*G)/np.linalg.norm(H)/np.linalg.norm(G)
    comm=H@G-G@H
    xx=np.column_stack((G.reshape(-1),np.eye(128).reshape(-1)))
    ab=np.linalg.lstsq(xx,H.reshape(-1),rcond=None)[0]
    rel=np.linalg.norm(H-ab[0]*G-ab[1]*np.eye(128))/np.linalg.norm(H)
    return np.array([cos, np.linalg.norm(off)/np.linalg.norm(Hq), np.linalg.norm(comm)/np.linalg.norm(H)/np.linalg.norm(G),rel])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print('q parameters',qco)
models={}
for name,q in shapes.items():
    q=q/q.mean()
    def build(p):
        delta=np.zeros(12); delta[don]=p[0]; delta[hubs]=-p[1]
        return B+delta[:,None]*q
    def fun(p):
        Br=build(p)
        n=np.sum((Br@u[:,:8])**2,axis=1)
        return (Br.mean(1)-(p[2]-p[3]*n))
    r=least_squares(fun,[.0367,.0161,.005,.04],bounds=([0,0,-.1,0],[.15,.15,.1,.3]))
    Br=build(r.x); models[name]=Br
    print('\nshape',name,'parameters donor+,hub-,intercept,slope',r.x,'rms',np.sqrt(np.mean(r.fun**2)))
    print('residuals',r.fun)
    Bs=(Br-Br.mean(0))@u[:,:8]@u[:,:8].T
    K=Bs.T@(M.T-np.eye(12))@Bs
    DA=K@A
    print('DA norm',np.linalg.norm(DA),'rank',np.linalg.matrix_rank(DA),'K norm',np.linalg.norm(K))
    print('lambda, edit norm, [cosine, signal-offdiag, commutator, gram-residual]')
    for lam in [-.2,-.1,0,.05,.1,.2,.3,.5]:
        Ar=A-lam*DA
        print(lam,abs(lam)*np.linalg.norm(DA),metrics(Ar))
np.savez('/work/algebraic_models.npz',**models,shape_flat=shapes['flat'],shape_linear=shapes['linear_positive']/shapes['linear_positive'].mean(),shape_mild=shapes['mild'])
