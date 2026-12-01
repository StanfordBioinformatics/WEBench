# WHY: Inspect weights for sparsity, coefficient magnitudes and dyadic grid sizes to design exact expression arithmetic.
import numpy as np
for N in "AB":
    for l in range(1,5):
        for t in "Wb":
            v=W[f"{N}_{t}{l}"]
            nz=v[v!=0]
            dens=[float(x).as_integer_ratio()[1].bit_length()-1 for x in nz]
            u,c=np.unique(nz,return_counts=True)
            ix=np.argsort(-c)[:7]
            print(N,t,l,v.shape,len(nz), (nz.min(),nz.max()) if nz.size else None, (min(dens),max(dens)) if dens else None, "top vals",list(zip(u[ix].tolist(),c[ix].tolist())))
