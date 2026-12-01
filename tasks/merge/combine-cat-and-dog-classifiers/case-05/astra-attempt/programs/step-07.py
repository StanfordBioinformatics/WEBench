# WHY: Form residual-block parameter Gram matrices for channel selection; no network is evaluated.
import numpy as np,sys
sys.path.insert(0,'/work')
from merge_utils import *
D=np.load('/work/sources.npz'); E=np.load('/work/early.npz')
T3=fold_input(block_conv(D['A_c3_W'],D['B_c3_W']),E['U2'])
b3=np.concatenate([D[s+'_c3_b'] for s in 'AB'])
T4=np.concatenate([D[s+'_c4_W'] for s in 'AB'])
b4=np.concatenate([D[s+'_c4_b'] for s in 'AB'])
T5=block_conv(D['A_c5_W'],D['B_c5_W'])
b5=np.concatenate([D[s+'_c5_b'] for s in 'AB'])
Z3=descriptor(T3,b3,E['K2'],spatial(1,7,1.25,.2))
G3=Z3@Z3.T
Z4=T4[:,0,:,0]@root(spatial(7,1,1.25,.2))
G4=Z4@Z4.T
n3raw=np.concatenate([np.sqrt((D[s+'_c3_W']**2).sum((1,2,3))) for s in 'AB'])
n5raw=np.concatenate([np.sqrt((D[s+'_c5_W']**2).sum((1,2,3))) for s in 'AB'])
# Discount initialization-sized, unstructured filter energy in the selection metric.
a3=np.maximum(1-(1/3)/(n3raw**2),.025)
negmean=np.minimum(T5.sum((1,2,3)),0)**2/(128*9)
a5=np.maximum(1-((1/3)+negmean)/(n5raw**2),.025)
# Positive similarity guards avoid treating two opposite nonlinear factors as equivalent.
Gh=psd(np.maximum(G3,0)*np.maximum(G4,0))
Gh=Gh*a3[:,None]*a3[None,:]
# Keep bias coordinates in the parameter descriptor.
Gh+=np.outer(b4,b4)*np.sqrt(a3[:,None]*a3[None,:])
Gh=psd(Gh)
# The convolutional branch is compared in the metric induced by its input-weight descriptors.
Kh=.35*np.diag(np.diag(Gh))+.45*Gh+.20*np.outer(np.sqrt(np.diag(Gh)),np.sqrt(np.diag(Gh)))
Ks=spatial(3,3,1,.2)
T5flat=T5.reshape(256,256,9)
G5=np.einsum('oiq,ij,pjr,qr->op',T5flat,Kh,T5flat,Ks,optimize=True)
G5+=np.outer(b5,b5)
G5*=a5[:,None]*a5[None,:]
G5=psd(G5)
Gr=Gh+.5*G5
F=block_mat(D['A_fc_W'],D['B_fc_W'])
H=block_mat(D['A_head_W']-D['A_head_W'].mean(0),
            D['B_head_W']-D['B_head_W'].mean(0))
rel=np.linalg.norm(H,axis=0)
importance=np.sqrt(((rel[:,None]*F)**2).sum(0)+.05*np.concatenate([D[s+'_att_v'] for s in 'AB'])**2)
for name,G in [('Gh',Gh),('G5',G5),('Gr',Gr)]:
    C=normcorr(G); np.fill_diagonal(C,-1)
    print(name,'norms',np.round(np.quantile(np.sqrt(np.diag(G)),[0,.1,.25,.5,.75,.9,1]),3),
          'nearest cos',np.round(np.quantile(C.max(1),[0,.1,.25,.5,.75,.9,1]),3))
S=medoids(Gr,128,importance)
Uh=positive_fold(Gh,S,4,True)
Ur=positive_fold(Gr,S,4,True)
for name,G,U in [('h',Gh,Uh),('r',Gr,Ur)]:
    diag=np.diag(G)
    er=diag-2*np.sum(U*G[:,S],axis=1)+np.sum((U@G[np.ix_(S,S)])*U,axis=1)
    print(name,'weighted parameter residual',np.sum(importance**2*er)/np.sum(importance**2*diag),
          'map row sums',np.round(np.quantile(U.sum(1),[0,.1,.5,.9,1]),3))
np.savez('/work/residual.npz',T3=T3,b3=b3,T4=T4,b4=b4,T5=T5,b5=b5,
         Gh=Gh,G5=G5,Gr=Gr,S=S,Uh=Uh,Ur=Ur,F=F,H=H,importance=importance,a3=a3,a5=a5)
