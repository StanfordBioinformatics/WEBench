# WHY: Identify structural partitions, constant gates, and recurrent dependencies from weights alone.
import numpy as np
D = np.load("/work/sources.npz")
np.set_printoptions(precision=7, suppress=True, linewidth=180)
for p in ["A","B"]:
    ih, hh, bi, bh, V = [D[p+"_"+k] for k in ["W_ih","W_hh","b_ih","b_hh","V"]]
    core = np.flatnonzero(np.any(hh[:128].reshape(2,64,64) != 0,axis=(0,2)))
    aux = np.setdiff1d(np.arange(64),core)
    print("\n",p,"core",core,"aux",aux)
    print("aux W_ih n:\n",ih[128+aux])
    print("aux bias columns r_i,r_h,z_i,z_h,n_i,n_h:\n",
          np.stack([bi[aux],bh[aux],bi[64+aux],bh[64+aux],bi[128+aux],bh[128+aux]],axis=1))
    print("aux candidate to core max",np.abs(hh[np.ix_(128+aux,core)]).max())
    M = hh[np.ix_(128+aux,aux)]
    print("aux recurrence nonzeros",np.count_nonzero(M),"diagonal",np.diag(M))
    print("aux recurrence offdiag max",np.abs(M-np.diag(np.diag(M))).max())
    print("core block norms", [np.linalg.norm(hh[np.ix_(g*64+core,core)]) for g in range(3)])
    print("core input:\n",ih[np.r_[core,64+core,128+core]])
    print("V aux norms",np.linalg.norm(V[:,aux],axis=0))
    np.savez("/work/partition_"+p+".npz",core=core,aux=aux)
