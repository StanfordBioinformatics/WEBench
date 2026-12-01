# WHY: Analyze block structure, constant-gate parameters, and weight-only ranks to identify a compression mechanism.
import numpy as np
D=np.load("/work/sources.npz")
for p in ("A","B"):
    I=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    core=np.flatnonzero(np.linalg.norm(R[:2],axis=(0,2))>0)
    aux=np.setdiff1d(np.arange(64),core)
    print("\nSOURCE",p,"core",core, "aux",aux)
    print("aux input gate row norms",np.linalg.norm(I[:2,aux],axis=2))
    print("aux bias sums r/z",np.round((bi+bh)[:2,aux],8))
    print("aux candidate bi/bh",np.round(bi[2,aux],7),np.round(bh[2,aux],7))
    print("aux candidate input rows\n",np.round(I[2,aux],7))
    print("aux recurrent n first 8 aux columns\n",np.round(R[2][np.ix_(aux,aux[:8])],5))
    print("core to aux n norm",np.linalg.norm(R[2][np.ix_(aux,core)]))
    print("aux to core gate norms", [np.linalg.norm(R[g][np.ix_(core,aux)]) for g in range(3)])
    print("aux readout", np.round(np.linalg.norm(D[p+"_V"][:,aux],axis=0),4))
    for name,a in [
        ("n aux-aux",R[2][np.ix_(aux,aux)]),
        ("n aux-core",R[2][np.ix_(aux,core)]),
        ("n aux-input+bias",np.column_stack([I[2,aux],bi[2,aux],bh[2,aux]])),
        ("core read aux",np.row_stack([R[g][np.ix_(core,aux)] for g in range(3)])),
    ]:
        print(name,"sv",np.round(np.linalg.svd(a,compute_uv=False),8))
    np.savez("/work/structure_"+p+".npz",core=core,aux=aux)
