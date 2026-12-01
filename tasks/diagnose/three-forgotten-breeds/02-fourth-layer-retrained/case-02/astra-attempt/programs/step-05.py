# WHY: Analyze class-space projections of conv4 using pseudoinverses and weight Gram matrices only.
import numpy as np
w=np.load('/work/source_weights.npz')
m=np.load('/work/maps.npz')
ds=np.load('/work/directions.npz')
A=m['C4']
Q=w['conv3_w'].reshape(96,-1)
grams={'identity':np.eye(96),
       'conv3_flat':Q@Q.T,
       'conv3_sum':w['conv3_w'].sum((2,3))@w['conv3_w'].sum((2,3)).T}
for name,G in list(grams.items())[1:]:
    d=np.sqrt(np.diag(G))
    grams[name+'_corr']=G/d[:,None]/d[None,:]
for method in ['signed','classpositive','guided']:
    D=ds[method]
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    print('\nMETHOD',method)
    for gn,G in grams.items():
        S=D@G@D.T
        R=D@A@G@D.T
        diag=np.diag(R)/np.diag(S)
        print(gn,'direct',np.round(diag,3),'low',np.argsort(diag)[:6])
        for reg in [0.0,0.1,1.0]:
            H=R@np.linalg.pinv(S+reg*np.eye(16),rcond=1e-6)
            out=np.diag(H)
            print(' whiten',reg,np.round(out,3),'low',np.argsort(out)[:6])
print('\nGroup-separated diagonal projections, signed:')
D=ds['signed']
for g in range(4):
    d=D[:,24*g:24*(g+1)]
    a=A[24*g:24*(g+1),24*g:24*(g+1)]
    s=(d*(d@a)).sum(1)/(d*d).sum(1)
    print(g,np.round(s,3))
