# WHY: Measure weight-only channel/spatial structure to guide an analytic architecture conversion.
import numpy as np
W=np.load('/work/source_weights.npz')
for l in range(1,7):
    a=W[f'conv{l}_w']
    m=a.reshape(a.shape[0],a.shape[1],-1)
    shares=[]
    for c in range(a.shape[1]):
        s=np.linalg.svd(m[:,c,:],compute_uv=False)
        shares.append(s[0]**2/np.sum(s*s))
    energy=np.sum(m*m,axis=(0,2))
    print('conv',l,'DS rank1 fraction',np.dot(shares,energy)/sum(energy),
          'share percentiles',np.round(np.percentile(shares,[0,25,50,75,100]),3))
    print('spatial energy',np.round(np.sum(a*a,axis=(0,1))/np.sum(a*a),3))
    print('DC / total energy',np.sum(np.sum(m,axis=-1)**2)/(m.shape[-1]*np.sum(m*m)))
    flat=a.reshape(a.shape[0],-1)
    norm=np.linalg.norm(flat,axis=1)
    cos=flat@flat.T/(norm[:,None]*norm[None,:])
    np.fill_diagonal(cos,-1)
    print('nearest positive cosine',np.round(np.percentile(cos.max(1),[0,25,50,75,100]),3))
    print('bias/norm quantiles',np.round(np.percentile(W[f'conv{l}_b']/norm,[0,25,50,75,100]),3))
A=W['fc1_w']; B=W['fc2_w']
print('fc1 row sums:',np.round(A.sum(1),3))
print('fc1 row positive/negative dominance:',np.round(np.percentile(A.sum(1)/np.abs(A).sum(1),[0,10,25,50,75,90,100]),3))
print('fc1 col positive/negative dominance:',np.round(np.percentile(A.sum(0)/np.abs(A).sum(0),[0,10,25,50,75,90,100]),3))
print('fc2 row sums',np.round(B.sum(1),3))
print('fc2 singular values',np.round(np.linalg.svd(B,compute_uv=False),3))
print('conv6 per-output weight DC and bias:')
print(np.round(np.stack([W['conv6_w'].sum((1,2,3)),W['conv6_b']],1),2))
