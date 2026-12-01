# WHY: Inspect only supplied weights: edit support, signs, norms, and alignment with the original output weights.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
print("fc2 stats",F.min(),F.max(),np.linalg.norm(F),"bias",b)
cs=[8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"breed",c,"norm",np.linalg.norm(D),"range",D.min(),D.max(),"nonzeros",np.count_nonzero(D))
    print("row norms",np.round(np.linalg.norm(D,axis=1),6))
    R=D[c]-np.delete(D,c,axis=0)
    print("target row stats",D[c].min(),D[c].max(),D[c].mean(),"relative range",R.min(),R.max(),
          "relative sign fractions",np.mean(R>=0),np.mean(R<=0))
    print("dot F",np.sum(D*F),"target dot F",D[c]@F[c])
    print("singular values",np.round(np.linalg.svd(D,compute_uv=False)[:6],6))
