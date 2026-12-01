# WHY: Resolve correlated class directions and test padding-aware bias/kernel consistency using weights alone.
import numpy as np
z=np.load('/work/weights.npz'); ds=np.load('/work/directions2.npz')
B=z['conv5_w'][:,:,0,:]
occ=np.array([5,6,7,8,7,6,5])/8
A=(B*occ).sum(2)
b=z['conv5_b']
print('uniform mean least-squares:',-np.dot(A.sum(1),b)/np.dot(A.sum(1),A.sum(1)))
# Unchanged layers' scalar bias versus effective kernel-sum slopes.
for l,size in [(2,32),(3,16),(4,8),(6,8)]:
    T=z[f'conv{l}_w']
    kh,kw=T.shape[2:]
    dh=dw=2 if l==3 else 1
    oh=(size-np.abs(np.arange(kh)-kh//2)*dh)/size
    ow=(size-np.abs(np.arange(kw)-kw//2)*dw)/size
    rows=(T*oh[None,None,:,None]*ow[None,None,None,:]).sum((1,2,3))
    bias=z[f'conv{l}_b']
    slope=-np.dot(rows-rows.mean(),bias-bias.mean())/np.dot(rows-rows.mean(),rows-rows.mean())
    print('layer',l,'slope/intercept',slope,(bias+slope*rows).mean(),'resid std',np.std(bias+slope*rows))
for key in ['linear','positivehead','signedhead_posfeat','unitcontrast']:
    G=ds[key]; G=G-G.mean(0); Gn=G/(np.linalg.norm(G,axis=1,keepdims=True)+1e-12)
    print('\n',key)
    for m in [.30,.35,.40,.45,.50]:
        r=b+m*A.sum(1)
        r-=r.mean()
        align=Gn@r
        coeff=np.linalg.pinv(Gn@Gn.T,rcond=1e-6)@align
        print('mean',m,'align',np.round(align,3))
        print('coeff',np.round(coeff,3),'rank',np.argsort(coeff).tolist())
    # Joint weight-only regression on a constant offset and the uniform kernel sum.
    nuisance=np.stack([np.ones(128),A.sum(1)],axis=1)
    P=np.eye(128)-nuisance@np.linalg.pinv(nuisance)
    coeff=np.linalg.pinv(P@Gn.T,rcond=1e-6)@(P@b)
    print('joint coefficients',np.round(coeff,3),'rank',np.argsort(coeff).tolist())
    print('nuisance',np.linalg.lstsq(nuisance,b-Gn.T@coeff,rcond=None)[0])
print('class-direction correlations linear')
G=ds['linear']; Gn=G/np.linalg.norm(G,axis=1,keepdims=True)
print(np.round(Gn@Gn.T,2))
