# WHY: Analyze low-frequency kernel projections and parameter-only affine centering; no inputs or activations are computed.
import numpy as np
from scipy.spatial.distance import cdist
W=np.load('/work/source_weights.npz')
coords=np.array([(y,x) for y in range(-2,4) for x in range(-2,4)])
D=cdist(coords,coords)
C=np.exp(-D/2.5)+0.10*np.eye(36)
A=np.zeros((36,9))
for t,(y,x) in enumerate(coords):
    A[t,((y+2)//2)*3+(x+2)//2]=.25
E=np.zeros((36,15))
for i,(y,x) in enumerate([(y,x) for y in range(-1,2) for x in range(-2,3)]):
    E[np.where((coords==[y,x]).all(1))[0][0],i]=1
Q=np.linalg.solve(A.T@C@A,A.T@C@E)
K=np.einsum('rs,ocs->ocr',Q,W['conv1_w'].reshape(32,3,15))
np.savez('/work/stem_projection.npz',K=K.reshape(32,3,3,3),Q=Q,C=A.T@C@A)
for title,F in [('stem projected',K.reshape(32,-1))]+[(f'conv{i} DC',W[f'conv{i}_w'].sum((2,3))) for i in range(2,7)]:
    n=np.linalg.norm(F,axis=1)
    s=np.linalg.svd(F,compute_uv=False)
    e=np.cumsum(s*s)/sum(s*s)
    co=F@F.T/(n[:,None]*n[None,:]);np.fill_diagonal(co,-2)
    print(title, 'ranks .8 .9 .95',np.searchsorted(e,[.8,.9,.95])+1,
          'positive nearest',np.round(np.percentile(co.max(1),[0,25,50,75,100]),3),
          'negative nearest',np.round(np.percentile(co.min(1)+2*(np.eye(len(F))).min(1),[25,50,75]),3))
for l in range(2,7):
    A=W[f'conv{l}_w'].sum((2,3))
    b=W[f'conv{l}_b']
    z=A.sum(1)
    slope=-np.dot(z,b)/np.dot(z,z)
    residual=b+slope*z
    print('conv',l, 'single DC-centering coefficient',round(slope,4),
          'bias RMS',round(np.sqrt(np.mean(b*b)),4),
          'residual RMS',round(np.sqrt(np.mean(residual*residual)),4),
          'residual mean',round(np.mean(residual),4))
print('stem transformed filter norms',np.round(np.linalg.norm(K.reshape(32,-1),axis=1),2))
