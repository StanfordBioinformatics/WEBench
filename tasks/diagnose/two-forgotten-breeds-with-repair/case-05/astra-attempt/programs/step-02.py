# WHY: Compare class-aligned weight products, norms, and spectra; no inputs or activations are evaluated.
import numpy as np
z = np.load("/work/original.npz")
H = z["fc2_w"]
H = H - H.mean(axis=0)
F = z["fc1_w"]
V = z["conv6_w"][:,:,:,0]
U = z["conv5_w"][:,:,0,:]
names = ["".join(chr(int(c)) for c in r if c) for r in z["names_ascii"]]
D = H @ F
E = np.einsum("jo,oik->jik", D, V)
K = np.einsum("jok,oiv->jikv", E, U)
Es = E.sum(axis=2)
Ks = K.sum(axis=(2,3))
def norm(a):
    return np.linalg.norm(a.reshape(len(a),-1),axis=1)
print("j name | headnorm bias | Fc1-product norm | conv6-product norm | conv5-product norm | spatial-sum norm | E_sum dot conv5_b")
for j in range(12):
    print(j, names[j], *[round(float(v),5) for v in
          (norm(H)[j], z["fc2_b"][j],norm(D)[j],norm(E)[j],norm(K)[j],norm(Ks)[j],Es[j]@z["conv5_b"])])
for k in ["conv5_w", "conv6_w", "fc1_w", "fc2_w"]:
    a=z[k].reshape(z[k].shape[0],-1)
    s=np.linalg.svd(a,compute_uv=False)
    print(k, "singular values", np.round(s[:24],4),
          "last",np.round(s[-5:],4))
print("class correlation of K")
a=K.reshape(12,-1)
print(np.round((a@a.T)/np.outer(norm(a),norm(a)),2))
print("conv5 row norm range",np.quantile(norm(U),[0,.1,.25,.5,.75,.9,1]))
print("conv6 row norm range",np.quantile(norm(V),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/contractions.npz", H=H,D=D,E=E,K=K)
