# WHY: Compare original and spatially projected kernel energies in the same explicit coefficient metric.
import numpy as np,sys
sys.path.insert(0,'/work')
from weight_design import corr,projection,full_residual,aggregate,metric_features
W=np.load('/work/source_weights.npz');C=np.load('/work/design_centers.npz')
D=np.load('/work/operators.npz');Z=np.load('/work/channel_groups_positive_final.npz')
R=full_residual(W)*C['residual_gate'][:,None,None,None]
F=np.zeros((128,96,3,9))
for t in range(7):
    F[:,:,:,t:t+3]+=np.einsum('oj,jihw->oihw',W['conv5_w'][:,:,0,t],R,optimize=True)
F=np.repeat(np.repeat(F,2,axis=2),2,axis=3)/4
original=[
    W['conv1_w']/C['c1'][:,None,None,None],
    W['conv2_w']*C['c1'][None,:,None,None]/C['c2'][:,None,None,None],
    2*W['conv3_w']*C['c2'][None,:,None,None]/C['c3'][:,None,None,None],
    F*C['c3'][None,:,None,None]/C['c5'][:,None,None,None],
    W['conv6_w']*C['c5'][None,:,None,None]/C['c6'][:,None,None,None]
]
coordinates=[
    (np.arange(-1,2),np.arange(-2,3),1.25,True),
    (np.arange(-2,3),np.arange(-1,2),1.25,False),
    (np.arange(-1,2)*2,np.arange(-1,2)*2,1.25,False),
    (np.arange(-2,4),np.arange(-8,10),1.5,False),
    (np.arange(-3,4),np.array([0]),1.25,False)]
widths=[16,32,48,96,96]
save={}
for l,(K,(ys,xs,ell,pool)) in enumerate(zip(original,coordinates)):
    _,Gy=projection(ys,ell,pool);_,Gx=projection(xs,ell,pool)
    norm=np.diag(np.kron(Gy,Gx)).mean()
    G=np.kron(corr(ys,ys,ell),corr(xs,xs,ell))/norm
    save[f'K{l}']=K;save[f'G{l}']=G
    A=aggregate(K,Z[f'labels{l-1}'],widths[l-1]) if l else K
    B=aggregate(D[f'K{l}'],Z[f'labels{l-1}'],widths[l-1]) if l else D['K0']
    Af=A.reshape(A.shape[0],A.shape[1],-1)
    e1=np.einsum('ois,st,oit->o',Af,G,Af,optimize=True)
    e2=(metric_features(B,D[f'G{l}'])**2).sum(axis=1)
    print('stage',l,'original/projected norm ratios',
          np.round(np.quantile(np.sqrt(e1/e2),[0,.1,.25,.5,.75,.9,1]),3))
np.savez('/work/unprojected_operators.npz',**save)
