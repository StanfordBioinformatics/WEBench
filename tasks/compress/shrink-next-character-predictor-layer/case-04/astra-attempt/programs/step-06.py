# WHY: Compare algebraic compression metrics only, including exact LayerNorm-nullspace removal.
import numpy as np
P=np.eye(128)-np.ones((128,128))/128
z=np.load('/work/prior_geometry.npz')
U=np.asarray(W['l0_mlp_in_w'],dtype=np.float64)
g=np.asarray(W['l0_ln2_g'],dtype=np.float64)
X=P@(g[:,None]*U)
Cz=z['Cz']
# Five-percent isotropic shrinkage guards against uncertainty in the geometric proxy.
C=.95*Cz+.05*np.trace(Cz)/127*P
ev,V=np.linalg.eigh(C)
L=(V*np.sqrt(np.maximum(ev,0)))@V.T
Li=(V*np.where(ev>1e-10,1/np.sqrt(np.maximum(ev,1e-10)),0))@V.T
Z=L@X
D=np.asarray(W['l0_mlp_out_w'],dtype=np.float64)@P
F=P@(np.asarray(W['lnf_g'])[:,None]*np.asarray(W['head_w'],dtype=np.float64))
p=z['p']
H=F@(np.diag(p)-np.outer(p,p))@F.T
H*=127/np.trace(H)
H=.5*P+.5*H
eh,vh=np.linalg.eigh(H)
Hs=(vh*np.sqrt(np.maximum(eh,0)))@vh.T
Dh=D@Hs
Rlin=Dh@Dh.T
d=np.diag(Rlin).copy()
n=np.linalg.norm(Z,axis=0)
Corr=(Z.T@Z)/np.outer(n,n)
Corr=np.clip(Corr,-1,1)
Rs={
    'diagonal': np.diag(d),
    'linear_diagonal':Rlin+np.diag(d),
    'linear_angular_diagonal':Rlin+Rlin*Corr+np.diag(d)
}
for name,R in Rs.items():
    ee,Q=np.linalg.eigh(Z@R@Z.T)
    Q=Q[:,-20:]
    Y=Q@(Q.T@Z)
    E=Z-Y
    Xc=Li@Y
    print(name)
    print('  retained objective',ee[-20:].sum()/ee.sum(),
          'preprojection norm ratio quantiles',np.quantile(np.linalg.norm(Y,axis=0)/n,[0,.1,.5,.9,1]))
    print('  plain weighted weight error',np.linalg.norm(E)**2/np.linalg.norm(Z)**2,
          'linear-down relative error',np.linalg.norm(E@Dh)**2/np.linalg.norm(Z@Dh)**2)
    print('  reconstructed gauge-weight norm',np.linalg.norm(Xc),
          'original gauge-weight norm',np.linalg.norm(X))
R=Rs['linear_angular_diagonal']
print('Angular metric offdiagonal RMS',np.sqrt(np.mean((Corr-np.eye(512))**2)))
print('Final metric condition numbers',ev[-1]/ev[1],np.linalg.eigvalsh(R)[-1]/np.linalg.eigvalsh(R)[0])
np.savez('/work/compression_objective.npz',P=P,X=X,C=C,L=L,Li=Li,Z=Z,R=R,d=d,
         H=H,mz=z['mu_x']/z['sx'],g=g)
