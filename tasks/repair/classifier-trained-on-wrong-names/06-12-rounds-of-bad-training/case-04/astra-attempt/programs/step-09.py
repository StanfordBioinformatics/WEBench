# WHY: Construct a narrower first-layer repair from weight-derived suppression directions, preserving generic units' class structure.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
bad=np.array([0,1,2,4,5,6,8,10,11]); good=np.array([7,3,9])
m=A.mean(1); var=A.var(1)
initvar=1/(3*128)
signal=np.clip((var-initvar)/(np.quantile(var,.75)-initvar),0,1)
reference=float(np.median(m[var>=np.quantile(var,.5)]))
d=B[good].mean(0)-B[bad].mean(0)
cs=np.sqrt(np.mean((B-B.mean(0))**2,axis=0))
t=d/(cs+.025)
slope=float(np.cov(m,t,ddof=0)[0,1]/np.var(t))
shift=signal*np.minimum(slope*np.maximum(-t,0),np.maximum(reference-m,0))
bias_gain=float(np.cov(m,a,ddof=0)[0,1]/np.var(m))
Anew=A+shift[:,None]
anew=a+bias_gain*shift
# Identify the separated high-common-mean cluster using the largest upper-half gap.
order=np.argsort(m)
sm=m[order]
gaps=np.diff(sm)
upper=np.arange(64,127)
cut=int(upper[np.argmax(gaps[upper])])+1
generic_mask=np.zeros(128,dtype=bool); generic_mask[order[cut:]]=True
generic=m*generic_mask
D=np.c_[B,b]
da=D[good].mean(0)-D[bad].mean(0)
Q=np.linalg.qr(np.c_[da,np.r_[np.ones(128),0.],np.r_[generic,0.]])[0]
C=D-D@Q@Q.T
C-=C.mean(0)
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]
G=np.zeros((12,12))
for ids in groups: G[np.ix_(ids,ids)]=.25
H=np.eye(12)-G
R=H@C
norms=np.linalg.norm(R[:,:128],axis=1)
scales=np.ones(12)
for ids in groups:
    scales[ids]=np.sqrt(np.mean(norms[ids]**2))/norms[ids]
E=G@C+H@(scales[:,None]*R)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
print('suppression regression slope',slope)
print('reactivated units',np.where(shift>0)[0])
print('incoming shifts',shift[shift>0])
print('incoming edit norm',np.linalg.norm(Anew-A),'bias edit norm',np.linalg.norm(anew-a))
print('generic cluster',np.where(generic_mask)[0], 'gap',gaps[cut-1])
print('within-group output norms before',norms)
print('within-group scales',scales)
print('within-group norms after',np.linalg.norm(H@E[:,:128],axis=1))
print('group-mean preservation error',np.linalg.norm(G@(E-C)))
print('output nuisance projection residual',np.linalg.norm(E@Q))
print('fc2 edit norm',np.linalg.norm(E-D))
print('effective centered path norms',np.linalg.norm((H@E[:,:128])@(Anew-Anew.mean(1)[:,None]),axis=1))
np.savez('/work/final_design.npz',shift=shift,bias_gain=bias_gain,new_fc2=E,
         Q=Q,G=G,scales=scales,generic_mask=generic_mask,reference=reference,slope=slope)
