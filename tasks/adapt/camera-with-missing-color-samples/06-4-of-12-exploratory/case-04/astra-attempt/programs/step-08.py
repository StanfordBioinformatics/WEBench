# WHY: Implement a prescribed weight-only adaptation. ReLU's exact odd/even
# decomposition permits a wider linear correction through five reassigned channels.
# Covariance confidence damps uncertain local magnitude features, while an analytic
# moment correction accounts for lost contrast. No input examples are evaluated.
import numpy as np
D=np.load('/work/source_arrays.npz')
Z=np.load('/work/reconstruction.npz')
P=np.load('/work/wide_design.npz')
M=np.load('/work/mean_design.npz')
prune=np.load('/work/prune_map.npy')
F=D['conv1_w'].reshape(96,12)
K=Z['K']; H=Z['H']; mu=Z['mu']
a=P['A1']@K
beta=M['beta']
abs0=M['tail_factor']*M['abs0']
abs1=M['tail_factor']*M['abs1']
original=D['conv2_w'].transpose(0,2,3,1).reshape(64,15,96)
raw_slots=[int(x) for x in prune[:4,0]]
constant_slot=int(prune[4,0])
mu_raw=H@mu+Z['offset']+2
base=np.load('/work/local_wiener.npz')
designs={}
for name,confidence in [
    ('wide_mean',np.ones(96)),
    ('wide_confidence',np.sqrt(Z['retained']))
]:
    V=original*confidence[None,None,:]
    for j,i,alpha in prune:
        j=int(j); i=int(i)
        V[:,:,i]+=abs(alpha)*V[:,:,j]
        V[:,:,j]=0
    local_linear=np.einsum('oki,is->oks',V,a)
    wide_linear=P['Lwide'].reshape(64,15,4)
    skip=.5*(wide_linear-local_linear)
    source_mean=np.einsum('oki,i->ok',original,.5*(beta+abs0))
    current_mean=np.einsum('oki,i->ok',V,.5*(beta+abs1))
    offset=source_mean-current_mean
    const=offset-np.einsum('oks,s->ok',skip,mu_raw)
    newV=V.copy()
    for s,j in enumerate(raw_slots):
        newV[:,:,j]=skip[:,:,s]
    newV[:,:,constant_slot]=const
    A={k:base[k].astype(np.float64).copy() for k in base.files}
    A['conv2_w']=newV.reshape(64,5,3,96).transpose(0,3,1,2).copy()
    for s,j in enumerate(raw_slots):
        A['conv1_w'][j]=0
        A['conv1_w'][j,0,s//2,s%2]=1
        A['bn1_g'][j]=np.sqrt(1+1e-5)
        A['bn1_b'][j]=0
        A['bn1_mean'][j]=-2
        A['bn1_var'][j]=1
    j=constant_slot
    A['conv1_w'][j]=0
    A['bn1_g'][j]=1
    A['bn1_b'][j]=1
    A['bn1_mean'][j]=0
    A['bn1_var'][j]=1
    np.savez('/work/'+name+'.npz',**A)
    print(name, "linear coefficient identity error:",
          np.max(np.abs(.5*local_linear+skip-.5*wide_linear)))
    print(name, "mean-offset identity error:",
          np.max(np.abs(current_mean+offset-source_mean)))
    print(name,"max absolute entry:",
          max(np.max(np.abs(x)) for x in A.values()),
          "raw slots",raw_slots,"constant slot",constant_slot)
    designs[name]=A
np.savez('/work/answer.npz',**designs['wide_confidence'])
print("Saved /work/answer.npz with",len(designs['wide_confidence']),"arrays.")
