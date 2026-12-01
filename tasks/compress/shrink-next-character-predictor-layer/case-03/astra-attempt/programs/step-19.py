# WHY: Construct analytic weight-SVD references with exact LayerNorm affine-bias preservation.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
z=np.load('/work/tensor_setup_relative.npz')
Z=z['Z'];g=z['g'];beta=w['l0_ln2_b'];Win=w['l0_mlp_in_w']
M=Z.T@(g[:,None]*Win)
P=np.eye(128)-np.ones((128,128))/128
C=z['Cz']+np.outer(z['mz'],z['mz'])
ev,V=np.linalg.eigh(Z.T@C@Z)
L=(V*np.sqrt(ev))@V.T
Li=(V/np.sqrt(ev))@V.T
N=L@M
G=w['l0_mlp_out_w']@P@w['l0_mlp_out_w'].T
metrics={'affine_composition':G+np.diag(np.diag(G)),
         'affine_up':np.diag(np.diag(G))}
for name,R in metrics.items():
    e,u=np.linalg.eigh(N@R@N.T); U=u[:,-20:][:,::-1]
    A=(Z@Li@U)/g[:,None];B=U.T@N
    b=w['l0_mlp_in_b']+beta@(Win-A@B)
    np.savez(f'/work/{name}.npz',A=A,B=B,b_in=b)
    print(name,'retained weight energy',e[-20:].sum()/e.sum(),
          'bias range',b.min(),b.max())
