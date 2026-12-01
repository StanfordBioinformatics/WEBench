# WHY: Decompose the edit tensors by coefficient scale and compare changed rows using weights only.
import numpy as np
A=np.asarray(W['fc1_w']); F=np.asarray(W['fc2_w'])
targets=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(targets):
    D=np.asarray(W[f'edit{j}_dw'])
    print("\nEDIT",j,"TARGET",c)
    nz=np.where(np.linalg.norm(D,axis=1)>0)[0]
    for k in nz:
        d=D[k]
        print("row",k)
        for lo,hi in [(0,.005),(.005,.08),(.08,np.inf)]:
            m=(abs(d)>=lo)&(abs(d)<hi)
            print("band",lo,hi,"count",m.sum(),"sum",d[m].sum(),
                  "fc1 row-sum product",d[m]@A[m].sum(axis=1),
                  "target fc2 product",d[m]@F[c,m])
        print("coordinates > .005",
              [(int(i),round(float(d[i]),5)) for i in np.where(abs(d)>.005)[0]])
    if len(nz)==2:
        k=nz[nz!=c][0]
        x=D[c]; y=D[k]
        print("row cosine",x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
        print("foil/target ratios",
              [(int(i),round(float(y[i]/x[i]),4)) for i in np.where((abs(x)>.005)|(abs(y)>.005))[0]])
