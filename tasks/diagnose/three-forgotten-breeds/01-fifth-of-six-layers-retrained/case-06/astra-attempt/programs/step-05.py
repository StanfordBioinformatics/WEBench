# WHY: Test class-aligned affine weight residuals over coefficients suggested by the unchanged residual block.
import numpy as np
z=np.load('/work/weights.npz'); ds=np.load('/work/directions2.npz')
B=z['conv5_w'][:,:,0,:]; C=z['conv6_w'][:,:,:,0]
occ=np.array([5,6,7,8,7,6,5])/8
A=(B*occ).sum(2)
F=z['fc2_w']; Fc=F-F.mean(0); H=z['fc1_w']
dirs={k:ds[k] for k in ds.files}
dirs['padlinear']=(Fc@H)@(C*occ).sum(2)
dirs['padposhead']=np.maximum(np.maximum(Fc,0)@H,0)@(C*occ).sum(2)
dirs['padposfeature']=np.maximum(Fc@H,0)@(C*occ).sum(2)
for key in ['linear','positivehead','signedhead_posfeat','padlinear','padposhead','padposfeature']:
    G=dirs[key]; G=G-G.mean(0); Gn=G/np.linalg.norm(G,axis=1,keepdims=True)
    print('\n',key)
    for m in [.55,.65,.75,.85,.95]:
        r=z['conv5_b']+m*A.sum(1)+.10
        align=Gn@r
        coeff=np.linalg.solve(Gn@Gn.T+.25*np.eye(16),align)
        print('m',m,'align',np.round(align,3),'lowest',np.argsort(align)[:5].tolist())
        print(' ridge coeff',np.round(coeff,3),'lowest',np.argsort(coeff)[:5].tolist())
print('Conv5 padding-weighted mean kernel sums')
print(np.round(A.sum(1),3))
np.savez('/work/directions3.npz',**dirs)
