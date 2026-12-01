# WHY: Test affine and scale relationships between weight matrices, including low-rank projection effects.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference_components.npz")
C5=r["R5_2"]; C0=r["R0_2"]; C1=r["Rcenter_2"]
np.set_printoptions(precision=6,suppress=True,linewidth=160)
def fit(target, basis):
    X=np.stack([p.ravel() for p in basis],axis=1)
    c=np.linalg.lstsq(X,target.ravel(),rcond=None)[0]
    E=target-sum(ci*p for ci,p in zip(c,basis))
    return c,np.linalg.norm(E)
for j in [0,1,2,3,4,6,7,8,9]:
    print("D1",j,"from D1_5 and A",fit(D1[j],[D1[5],A]))
    print("D2",j,"from R5 and B",fit(D2[j],[C5,B]))
print("\nD2_6 rowwise fit to R5 and source")
for i in range(12):
    print(i,fit(D2[6,i],[C5[i],B[i]]))
print("\nC6 from centered reference matrices")
def ctr(X): return X-X.mean(0)
print(fit(ctr(B+D2[6]),[ctr(B+C5)]))
print(fit(ctr(D2[6]),[ctr(C5),ctr(B)]))
# Singular subspace relation of the two first-layer edits:
for j,k in [(6,5),(9,2),(4,2),(0,5)]:
    u,s,v=np.linalg.svd(D1[k],full_matrices=False)
    uk=u[:,:12]; vk=v[:12].T
    d=D1[j]
    print("D1 subspace pair",j,k,"captured row, column, both",
          np.linalg.norm(d@vk)**2/np.linalg.norm(d)**2,
          np.linalg.norm(uk.T@d)**2/np.linalg.norm(d)**2,
          np.linalg.norm(uk.T@d@vk)**2/np.linalg.norm(d)**2)
# Test candidate 6 against rank-12 SVD of affine source/candidate-5 combinations.
# This is parameter fitting solely to weight tensors, not to behavior.
from scipy.optimize import minimize
def trunc12(X):
    u,s,v=np.linalg.svd(X,full_matrices=False)
    return (u[:,:12]*s[:12])@v[:12]
def obj(t):
    return np.linalg.norm(D1[6]-trunc12(t[0]*D1[5]+t[1]*A))**2
res=minimize(obj,[2.4,0.4],method="Nelder-Mead",options={"maxiter":200,"xatol":1e-8})
print("D1_6 affine rank12 approximation",res.x,"residual",np.sqrt(res.fun))
