# WHY: Derive coordinate changes and a linear kernel residual entirely from source and synthesized weight factors.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from scipy.linalg import helmert
from scipy.special import ndtr
f=np.load('/work/factors38.npz'); p=np.load('/work/patch_final.npz')
m=np.load('/work/meta_final.npz'); w=np.load('/work/source_weights.npz')
D=f['coefficients']; Rin=f['Rin'].astype(float); Lout=f['Lout'].astype(float)
u,s,vt=np.linalg.svd(D[0],full_matrices=False)
root=np.sqrt(s); inv=1/root
J0=(root[:,None]*vt)@Rin
L0=(Lout@u)*root[None,:]
K0=np.array([(inv[:,None]*u.T)@dh@(vt.T*inv[None,:]) for dh in D[1:]])
Qc=helmert(8,full=False).T
Ccorr=-(Qc.T@m['readout'][:,64:]*m['gate3'][None,:])@L0[64:]
uc,sc,vc=np.linalg.svd(Ccorr,full_matrices=True)
rotation=np.vstack([vc[7:],vc[:7]])
J=rotation@J0; L=L0@rotation.T
K=np.array([rotation@kh@rotation.T for kh in K0])
decoder=(Qc@uc)*sc[None,:]
print('local-factor condition number',s[0]/s[-1])
print('class residual singular values',sc,'condition',sc[0]/sc[-1])
# Recover the affine part of the first rectifier in the discarded kernel directions.
meanpatch=np.repeat(p['color'],64)
mu=p['F']@meanpatch+np.tile(w['conv1_b'],4)
gate1=ndtr(mu/np.tile(p['gamma1'],4))
FA=p['A']*gate1[:,None]
T=np.load('/work/kernel_final.npy')
Rtrue=np.einsum('oipq,ik->okpq',T,FA.astype(np.float32),optimize=True).astype(float)
del T
coeff=np.array([Lout@dh@Rin@FA for dh in D])
Rhat=(coeff.reshape(5,-1).T@f['attention'].reshape(5,-1)).reshape(128,20,64,64)
residual=Rtrue-Rhat
hout=f['hout'].astype(float)
normtrue=np.linalg.norm(Rtrue*hout[:,None,None,None])
normres=np.linalg.norm(residual*hout[:,None,None,None])
print('linear-kernel residual / source norm',normres/normtrue)
np.save('/work/linear_residual.npy',residual)
np.savez('/work/state_design.npz',J=J,L=L,K=K,decoder=decoder,Qc=Qc,
         attention=f['attention'][1:],params=f['params'],hout=hout,gate1=gate1)
