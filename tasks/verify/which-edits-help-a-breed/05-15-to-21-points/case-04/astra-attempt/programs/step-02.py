# WHY: Analyze head weights and edit directions, without computing any network activations.
import numpy as np
W = np.load("/work/weights.npz")
A = W["fc1_w"]; a = W["fc1_b"]; F = W["fc2_w"]
targets = [1,12,19,16,3,6,7,14,5,13]
print("fc1 singular values:", np.round(np.linalg.svd(A,compute_uv=False),4))
print("fc1 row stats: index, norm, bias, min, max, fc2 column norm")
for i in range(128):
    print(i, *np.round([np.linalg.norm(A[i]),a[i],A[i].min(),A[i].max(),np.linalg.norm(F[:,i])],5))
print("head weight projections")
Fc = F-F.mean(axis=0)
for j,c in enumerate(targets):
    D = W[f"edit{j}_dw"]; d = D[c]
    v = Fc[c]
    coef = np.linalg.lstsq(np.vstack([F,np.ones(128)]).T,d,rcond=None)[0]
    residual = d-coef@np.vstack([F,np.ones(128)])
    print(j,c, "cos target", d@v/(np.linalg.norm(d)*np.linalg.norm(v)),
          "cos all", np.round(Fc@d/(np.linalg.norm(Fc,axis=1)*np.linalg.norm(d)),3),
          "rowspace residual fraction",np.linalg.norm(residual)/np.linalg.norm(d),
          "composition norm",np.linalg.norm(d@A),"bias product",d@a)
    ix=np.argsort(abs(d))[-12:][::-1]
    print("largest edit components:",list(zip(ix,np.round(d[ix],5),np.round(a[ix],4))))
