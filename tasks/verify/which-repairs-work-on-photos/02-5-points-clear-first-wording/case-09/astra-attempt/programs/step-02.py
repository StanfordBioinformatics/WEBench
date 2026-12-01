# WHY: Compare edit directions, bias changes, and head row structure without evaluating networks.
import numpy as np
W=np.load('/work/weights_copy.npz')
A=np.column_stack([W['fc1_w'],W['fc1_b']]); B=np.column_stack([W['fc2_w'],W['fc2_b']])
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for k in range(2):
    X=np.array([d[k].ravel() for d in D])
    print('Edit cosine layer',k+1,'\n',(X@X.T)/(np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(X,axis=1)[None,:]))
print('Source fc1 bias range',A[:,-1].min(),A[:,-1].max(),np.linalg.norm(A[:,-1]))
print('Source fc2 biases',B[:,-1])
print('Source fc2 row means',B[:,:-1].mean(1))
print('Source fc2 row norms',np.linalg.norm(B[:,:-1],axis=1))
for j,(a,b) in enumerate(D):
    print('\nCANDIDATE',j)
    print('dA bias / weight norm',np.linalg.norm(a[:,-1]),np.linalg.norm(a[:,:-1]))
    print('dB bias',b[:,-1])
    print('B row means',(B+b)[:,:-1].mean(1))
    print('B row norms',np.linalg.norm((B+b)[:,:-1],axis=1))
    print('dA col norm top',sorted(enumerate(np.linalg.norm(a,axis=0)),key=lambda x:-x[1])[:8])
    u,s,v=np.linalg.svd(a,full_matrices=False)
    print('dA main right vector range',v[0,:-1].min(),v[0,:-1].max(),'bias',v[0,-1],'sum',v[0,:-1].sum())
    print('dA main left range',u[:,0].min(),u[:,0].max(),'mean',u[:,0].mean())
    print('dB leading left vectors\n',np.linalg.svd(b,full_matrices=False)[0][:,:3].T)
