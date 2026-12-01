# WHY: Diagnose compressible structure via spectra, row norms, and pairwise weight similarities.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["base","A","B"]:
    for layer in ["conv6","fc1","fc2"]:
        M=W[p+"_"+layer+"_w"].reshape(W[p+"_"+layer+"_w"].shape[0],-1)
        b=W[p+"_"+layer+"_b"]
        N=np.column_stack([M,b])
        norms=np.linalg.norm(N,axis=1)
        U=N/np.maximum(norms[:,None],1e-30)
        C=U@U.T
        np.fill_diagonal(C,-np.inf)
        best=np.max(C,axis=1)
        s=np.linalg.svd(N,compute_uv=False)
        print(p,layer,"norm quantiles",np.quantile(norms,[0,.1,.25,.5,.75,.9,1]))
        print("  singular values",s[::8],"last",s[-8:])
        print("  nearest cosine",np.quantile(best,[0,.1,.25,.5,.75,.9,1]))
        if layer!="fc2":
            print("  closest pairs", sorted([(float(C[i,j]),i,int(j)) for i,j in enumerate(C.argmax(1))],reverse=True)[:12])
for l in ["conv6_w","fc1_w"]:
    base=W["base_"+l].reshape(128,-1)
    da=W["A_"+l].reshape(128,-1)-base
    db=W["B_"+l].reshape(128,-1)-base
    for name,M in [("A-base",da),("B-base",db),("A-B",da-db)]:
        s=np.linalg.svd(M,compute_uv=False)
        print(l,name,"sv",s[:16],s[16::8],s[-8:])
    print("delta cosine",np.sum(da*db)/np.linalg.norm(da)/np.linalg.norm(db))
