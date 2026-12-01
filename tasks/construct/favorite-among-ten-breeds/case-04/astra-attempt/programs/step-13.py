# WHY: Apply a stated analytic max-pool surrogate: a positive pre-ReLU offset
# of 0.85 times the source's post-pool channel gauge, with matching channel scaling.
# This is a parameter transformation, not fitting to evaluated activations.
import numpy as np, sys
from pathlib import Path
sys.path.insert(0,'/work')
p=Path('/work/build_front.py')
s=p.read_text()
s=s.replace("k3,b3,D3,C3,st3=merge_refined(K.reshape(96,32,3,3),b+db,M['m3']/1.9,48,",
"""k3,b3,D3,C3,st3=merge_refined(K.reshape(96,32,3,3),b+db+.85*M['m3'],M['m3'],48,""")
s=s.replace('D3*=1.3',
'''# The pooled units have a less strongly rectified coefficient-space geometry.
PG=k3.reshape(48,-1)@np.kron(C2,Csp)@k3.reshape(48,-1).T
R=PG/np.sqrt(np.maximum(np.diag(PG)[:,None]*np.diag(PG)[None,:],1e-12))
C3=.85*R+.15*R*R+1e-5*np.eye(48)''')
p.write_text(s)
exec(compile(s,'build_front.py','exec'))
exec(compile(Path('/work/build_late.py').read_text(),'build_late.py','exec'))
# Rebuild the anchored nonnegative spatial decoder.
from weight_design import spatial_metric
from late_decoder import decoder_fit, coeff_error
F=np.load('/work/front.npz'); L=np.load('/work/late_factors.npz')
A=L['K54'].reshape(128,48,27); C=F['C3']
P=L['k4'].copy(); P0=P.copy(); Ddc=L['Ddc'].copy()
center0=L['b4']+P.sum(1)
H=P@C@P.T; Kdc=A.sum(2)
corr=Kdc@C@P.T
corr/=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',Kdc,C,Kdc)[:,None]*
                        np.diag(H)[None,:],1e-12))
mask=np.zeros((128,16),bool)
for i in range(128):
    idx=np.argsort(-corr[i])[:5]
    mask[i,idx[corr[i,idx]>.15]]=True
    mask[i,Ddc[i]>0]=True
Z=decoder_fit(A,C,P,Ddc,mask)
imp=F['imp5']; imp/=imp.mean()
Cs=spatial_metric([(y,x) for y in [-1,0,1] for x in range(-4,5)])
n0=np.sqrt(np.einsum('ri,ij,rj->r',P0,C,P0))
for step in range(4):
    Hc=np.einsum('o,orp,pq,osq->rs',imp,Z,Cs,Z,optimize=True)
    Bc=np.einsum('o,orp,pq,oiq->ri',imp,Z,Cs,A,optimize=True)
    ridge=.3*np.trace(Hc)/16
    P=.65*np.linalg.solve(Hc+ridge*np.eye(16),Bc+ridge*P0)+.35*P
    n=np.sqrt(np.einsum('ri,ij,rj->r',P,C,P)); scale=n/n0
    P/=scale[:,None]; Z*=scale[None,:,None]; Ddc*=scale[None,:]
    Z=decoder_fit(A,C,P,Ddc,mask,start=Z,iterations=650)
    print('late refinement',step+1,'coefficient error',coeff_error(A,C,P,Z,imp))
b4=center0-P.sum(1)
PG=P@C@P.T
R=PG/np.sqrt(np.diag(PG)[:,None]*np.diag(PG)[None,:])
C4=(np.pi-1)*(.7*R+.3*R*R)+1e-5*np.eye(16)
np.savez('/work/spatial_decoder.npz',D5=Z.reshape(128,16,3,9),mask=mask,
         k4=P,b4=b4,C4=C4,prototype0=P0)
