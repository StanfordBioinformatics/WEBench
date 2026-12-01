# WHY: Separate encoder gain imbalance from readout-noise attenuation, using weight-space projections only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
z=np.load('/work/weights.npz'); p=np.load('/work/proposed_design.npz')
A=p['Anew'][:,:128]; B=p['Bnew'][:,:128]; F=z['conv6_w'].reshape(128,-1)
groups=[[0,5,7,10],[3,8,11,2],[4,6,9,1]]
Pg=np.zeros((12,12))
for g in groups: Pg[np.ix_(g,g)]=.25
H=np.eye(12)-np.ones((12,12))/12
mu=np.ones(128)/np.sqrt(128)
P=np.eye(128)-np.outer(mu,mu)
G=Pg@H@B@A@P
D=(np.eye(12)-Pg)@B@A@P
_,sg,vg=np.linalg.svd(G,full_matrices=False)
Qg=vg[:2].T
D-=D@Qg@Qg.T
_,sw,vw=np.linalg.svd(D,full_matrices=False)
Qw=vw[:8].T
for name,Q in [('group',Qg),('within',Qw)]:
    eg=np.linalg.eigvalsh(Q.T@A.T@A@Q)[::-1]
    eb=np.linalg.eigvalsh(Q.T@F@F.T@Q)[::-1]
    print(name,'encoder gains',np.sqrt(eg))
    print(name,'backbone gains',np.sqrt(eb))
    print(name,'trace gain ratio',np.sqrt(eg.sum()/eb.sum()))
    print(name,'per direction gains',np.linalg.norm(A@Q,axis=0))
    print(name,'per direction backbone gains',np.linalg.norm(F.T@Q,axis=0))
Q=np.column_stack([Qg,Qw])
Kh=Q.T@A.T@A@Q
Kb=Q.T@F@F.T@Q
e,V=np.linalg.eigh(Kh)
invroot=(V*(1/np.sqrt(e)))@V.T
gen=np.linalg.eigvalsh(invroot@Kb@invroot)
print('generalized backbone/head squared ratios',gen)
print('subspace singulars',sg[:2],sw[:8])
print('backbone/head trace global',np.trace(Kb)/np.trace(Kh))
np.savez('/work/encoder_geometry.npz',Qg=Qg,Qw=Qw,Kh=Kh,Kb=Kb)
