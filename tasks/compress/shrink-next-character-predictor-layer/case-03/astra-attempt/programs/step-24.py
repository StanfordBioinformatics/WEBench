# WHY: Measure worst-direction parameter reconstruction error and preservation of source singular directions.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
z=np.load('/work/tensor_setup_sensitive.npz')
Z=z['Z'];g=z['g']
M=Z.T@(g[:,None]*w['l0_mlp_in_w'])
U,s,Vt=np.linalg.svd(M,full_matrices=False)
print('source effective singular values',s[:25])
for name in ['tensor_downstream','tensor_convolution','tensor_sensitive','affine_composition','affine_up']:
    f=np.load(f'/work/{name}.npz')
    X=Z.T@(g[:,None]*(f['A']@f['B']))
    delta=M-X
    err=np.linalg.norm(U[:,:10].T@delta,axis=1)/s[:10]
    print(name,'spectral residual',np.linalg.norm(delta,2),'relative Frobenius residual',np.linalg.norm(delta)/np.linalg.norm(M),
          'first10 singular-direction relative errors',np.round(err,3))
