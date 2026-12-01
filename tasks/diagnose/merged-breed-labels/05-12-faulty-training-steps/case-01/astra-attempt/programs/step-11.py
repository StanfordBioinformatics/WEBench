# WHY: Form products of frozen convolution weights to obtain an independent structural reference for the head-shift analysis.
import numpy as np
from scipy.optimize import nnls
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
K6=np.asarray(W['conv6_w'])[:,:,:,0]
K5=np.asarray(W['conv5_w'])[:,:,0,:]
b=np.asarray(W['conv6_b'])
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
D=np.column_stack([V[6]-V[groups[0]].mean(0),
                   V[1]-V[groups[1]].mean(0),
                   V[11]-V[groups[2]].mean(0)])
one=np.ones(128)
N=np.column_stack([one,V.mean(0)])
Q=np.eye(128)-N@np.linalg.pinv(N)
X=np.column_stack([one,V.T])
# These are kernel products, not evaluations on an image or a feature vector.
Pfull=np.einsum('oiy,ijx->ojyx',K6,K5).reshape(128,-1)
Psum=K6.sum(2)@K5.sum(2)
for name,P in [('composite full',Pfull),('composite spatial sum',Psum)]:
    U,sv,_=np.linalg.svd(P,full_matrices=False)
    print('\n',name,'singulars',np.round(sv[:18],4))
    for r in [4,6,7,8,9,10,11,12,14,16,20]:
        Z=np.column_stack([U[:,:r],b])
        q=one-Z@np.linalg.lstsq(Z,one,rcond=None)[0]
        y=A@q/(q@q)
        c=np.linalg.lstsq(X,y,rcond=None)[0][1:]
        alpha=nnls(Q@D,Q@y)[0]
        e3=Q@y-Q@D@alpha
        alpha2=nnls(Q@D[:,[0,2]],Q@y)[0]
        e2=Q@y-Q@D[:,[0,2]]@alpha2
        improvement=128*np.log((e2@e2)/(e3@e3))-np.log(128)
        print('rank',r,'effN',round(q@q,1),'coefs',np.round(c,4))
        print('  merger amplitudes',np.round(alpha,4),'B1-vs-healthy BIC improvement',round(improvement,3))
np.savez('/work/composite_weight_reference.npz',full=Pfull,spatial=Psum)
