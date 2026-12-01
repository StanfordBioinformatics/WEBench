# WHY: Algebraically derive patch-moment estimates from supplied conv1/BN1 tensors.
# All products below are between weight-derived matrices; no image is processed.
import numpy as np
from itertools import combinations_with_replacement

Z = np.load("/work/source_arrays.npz")
A = Z["conv1_w"].reshape(96,12)
m, v = Z["bn1_mean"], Z["bn1_var"]
mu = np.linalg.lstsq(A, m, rcond=None)[0]
mu_color = np.linalg.lstsq(A.reshape(96,3,4).sum(axis=2), m, rcond=None)[0]
print("Unrestricted patch mean:\n", mu.reshape(3,2,2))
print("Spatially constant RGB mean:", mu_color)
print("Mean equation relative residuals:",
      np.linalg.norm(A@mu-m)/np.linalg.norm(m),
      np.linalg.norm(A@np.repeat(mu_color,4)-m)/np.linalg.norm(m))

pairs12 = list(combinations_with_replacement(range(12),2))
D = np.column_stack([A[:,i]*A[:,j]*(1 if i==j else 2)
                     for i,j in pairs12])
coef = np.linalg.lstsq(D,v,rcond=None)[0]
Cfull = np.zeros((12,12))
for (i,j), c in zip(pairs12,coef):
    Cfull[i,j] = Cfull[j,i] = c
print("Full moment system condition:", np.linalg.cond(D))
print("Full covariance eigenvalues:", np.linalg.eigvalsh(Cfull))
print("Full moment relative residual:", np.linalg.norm(D@coef-v)/np.linalg.norm(v))

H = np.array([[1,1,1,1], [1,-1,1,-1],
              [1,1,-1,-1], [1,-1,-1,1]], dtype=float)/2
pairs3 = list(combinations_with_replacement(range(3),2))
bases = []
for f in range(4):
    for i,j in pairs3:
        B = np.zeros((3,3))
        B[i,j] = B[j,i] = 1
        bases.append(np.kron(B, np.outer(H[f],H[f])))
bases = np.array(bases)
Ds = np.einsum("oi,kij,oj->ok", A,bases,A)
results = {}
for kind, scale in [("ordinary",np.ones(96)),
                    ("relative",1/np.maximum(v,0.01))]:
    c = np.linalg.lstsq(Ds*scale[:,None],v*scale,rcond=None)[0]
    C = np.einsum("k,kij->ij",c,bases)
    print("\nStructured", kind, "system condition:", np.linalg.cond(Ds*scale[:,None]))
    print("Relative moment residual:", np.linalg.norm(Ds@c-v)/np.linalg.norm(v))
    print("RMS fractional residual:", np.sqrt(np.mean(((Ds@c-v)/v)**2)))
    for f in range(4):
        B = np.zeros((3,3))
        for (i,j),z in zip(pairs3,c[6*f:6*f+6]):
            B[i,j]=B[j,i]=z
        print("Mode",f,"RGB covariance:\n",B)
        print("eigenvalues",np.linalg.eigvalsh(B))
    results["C_"+kind] = C
    results["coef_"+kind] = c

np.savez("/work/moment_algebra.npz", mu=mu, mu_color=mu_color,
         Cfull=Cfull, H=H, bases=bases, design=Ds, **results)
