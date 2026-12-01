# WHY: Examine weight-only unit signatures, sparsity, and recurrent dependencies.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for p in ["A", "B"]:
    I = W[p+"_W_ih"].reshape(3,64,8)
    R = W[p+"_W_hh"].reshape(3,64,64)
    bi = W[p+"_b_ih"].reshape(3,64)
    bh = W[p+"_b_hh"].reshape(3,64)
    print("\n", p)
    print("unit: input nonzero counts(r,z,n); recurrent counts; input norms; biases(r,z,n summed); recurrent column norm; V norm")
    for j in range(64):
        print(j, np.count_nonzero(I[:,j],axis=1), np.count_nonzero(R[:,j],axis=1),
              np.round(np.linalg.norm(I[:,j],axis=1),3),
              np.round((bi+bh)[:,j],3),
              round(np.linalg.norm(R[:,:,j]),3),
              round(np.linalg.norm(W[p+"_V"][:,j]),3))
    print("input matrix singular values:", np.linalg.svd(I.reshape(192,8),compute_uv=False))
    print("recurrent singular values:", np.linalg.svd(R.reshape(192,64),compute_uv=False))
