# WHY: Assess a rank-one inverse correction using least squares between weight-derived kernel matrices only.
import numpy as np
z=np.load('/work/original.npz')
U=z['conv5_w'].reshape(128,-1); b5=z['conv5_b']
cover=np.array([5,6,7,8,7,6,5],dtype=float)/8
C=np.einsum('oik,k->oi',z['conv6_w'][:,:,:,0],cover)
A=z['fc1_w']; F=z['fc2_w']; Fc=F-F.mean(0)
mu=.75; beta=-.1
p=np.tile(cover,96)
r=b5+mu*(U@p)-beta
e=p/(mu*(p@p))
K=A@C
M=K@U
target=np.outer(Fc@K@r,e)
print("estimated rank-one conv5 correction norm",np.linalg.norm(r)*np.linalg.norm(e),
      "fraction",np.linalg.norm(r)*np.linalg.norm(e)/np.linalg.norm(U))
print("class output coefficient",np.round(Fc@K@r,4))
print("head-kernel spectrum",np.round(np.linalg.svd(M,compute_uv=False)[[0,7,15,31,63,95,111,127]],4))
ss=np.linalg.eigvalsh(M@M.T)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for ridge in [.001,.01,.1,.3,1.,3.,10.]:
    v=np.linalg.solve(M@M.T+ridge*np.eye(128),M@e)
    df=-np.outer(Fc@K@r,v)
    relative=np.linalg.norm(df,axis=1)/np.linalg.norm(Fc,axis=1)
    explain=1-np.linalg.norm(v@M-e)**2/np.linalg.norm(e)**2
    print("ridge",ridge,"kernel functional coverage",explain,"edit norm",np.linalg.norm(df),
          "relative class norms",relative)
    print("v L1,L2,rowsum",np.sum(abs(v)),np.linalg.norm(v),v.sum())
# The alternative DC-only coefficient alignment has 96 input channels.
D=np.einsum('oik,k->oi',z['conv5_w'][:,:,0,:],cover)
MM=K@D
ee=np.ones(96)/(mu*96)
for ridge in [.01,.1,1.,3.,10.]:
    v=np.linalg.solve(MM@MM.T+ridge*np.eye(128),MM@ee)
    df=-np.outer(Fc@K@r,v)
    print("DC ridge",ridge,"coverage",1-np.linalg.norm(v@MM-ee)**2/np.linalg.norm(ee)**2,
          "edit norm",np.linalg.norm(df),"relative",np.linalg.norm(df,axis=1)/np.linalg.norm(Fc,axis=1))
