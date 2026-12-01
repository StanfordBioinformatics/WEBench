# WHY: Infer a rough DC-load signature from conv2 weight/bias tensors, to check the sparsity assumption for conv1 detail.
exec(open('/work/load_design.py').read())
w2=W['conv2_w']
def mask1(n0,off):
    z=np.arange(0,n0,2)[:,None]+off
    return ((z>=0)&(z<n0)).mean(0)
ms2=mask1(32,np.arange(-2,3))[:,None]*mask1(32,np.arange(-1,2))
Z=np.einsum('oiyx,yx->oi',w2,ms2)
print('DC operator singular values',np.round(np.linalg.svd(Z,compute_uv=False),2))
# stabilize weak directions by weak shrinkage to a common magnitude
base=.38
dc_load=np.linalg.solve(Z.T@Z+.10*np.eye(32),Z.T@(-W['conv2_b'])+.1*base)
print('DC loads',np.round(dc_load,2))
print('bias residual RMS',np.linalg.norm(W['conv2_b']+Z@dc_load)/8)
