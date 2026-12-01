# WHY: Compare class geometry and back-project weight-derived directions; no inputs or forward evaluations.
import numpy as np
names=['Abyssinian','Basset','Beagle','Bengal','Egyptian','Cocker','Setter','Maine']
F=np.asarray(W['fc2_w']); H=np.asarray(W['fc1_w'])
D=(F-F.mean(0))@H
def cos(a):
    n=np.linalg.norm(a,axis=1)
    return (a@a.T)/np.outer(n,n)
print("fc2 @ fc1 cosines:\n",np.round(cos(D),3))
print("cat within-quad cosine:")
cat=[0,3,4,7]; dog=[1,2,5,6]
for inds in [cat,dog]:
    a=D[inds]; a=a-a.mean(0)
    print(inds,np.round(cos(a),3))
M={}
for i in [1,2,3,5,6]:
    M[i]=np.asarray(W[f'conv{i}_w']).sum(axis=(2,3))
m=np.asarray(W['conv4_w']).sum(axis=(2,3))
M[4]=np.eye(96)
for group in range(4):
    M[4][24*group:24*(group+1),24*group:24*(group+1)]+=m[24*group:24*(group+1)]
for mode in ['signed','positive_directions','positive_weights','half_residual']:
    d=D.copy()
    for i in [6,5,4,3,2]:
        a=M[i].copy()
        if mode=='half_residual' and i==4: a=(a+np.eye(96))/2
        if mode=='positive_directions': d=np.maximum(d,0)
        if mode=='positive_weights': a=np.maximum(a,0)
        d=d@a
        d=d-d.mean(0)
        d=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
    print("\nMODE",mode)
    print("RGB DC weight products:\n",np.round(d@M[1],3))
    print("conv1 direction extremes:")
    for j in range(8):
        print(j, 'positive',np.argsort(d[j])[-5:][::-1].tolist(),
              'negative',np.argsort(d[j])[:5].tolist())
print("\nconv1 filter descriptors: index, RGB sums, highfrequency norm, bias")
K=np.asarray(W['conv1_w'])
for i,k in enumerate(K):
    print(i,np.round(k.sum((1,2)),2),round(float(np.linalg.norm(k-k.mean((1,2),keepdims=True))),2),round(float(W['conv1_b'][i]),3))
np.savez('/work/head_geometry.npz',D=D)
