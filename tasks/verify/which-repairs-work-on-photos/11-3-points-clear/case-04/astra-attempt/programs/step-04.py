# WHY: Identify algebraic repair mechanisms and isolate damage without evaluating any network.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
def fit(X,Y):
    c=np.vdot(X,Y)/np.vdot(X,X)
    return c,np.linalg.norm(Y-c*X)
for a,b in [(0,5),(2,6),(7,3),(4,8),(1,9)]:
    print("pair",a,b,"D1",fit(D1[a],D1[b]),"D2",fit(D2[a],D2[b]))
    c,_=fit(D1[a],D1[b])
    print("D2 residual by row after D1 scaling",np.linalg.norm(D2[b]-c*D2[a],axis=1))
print("A mean-removal fit", fit(np.column_stack([-np.repeat(A[:,:128].mean(1)[:,None],128,axis=1),np.zeros(128)]),D1[8]))
print("A right means norm",np.linalg.norm(A[:,:128].mean(1)*np.sqrt(128)))
for j in range(10):
    # Least squares between weight matrices is permitted.
    T=np.linalg.lstsq(B.T,D2[j].T,rcond=None)[0].T
    resid=D2[j]-T@B
    print("\nD2",j,"residual from output row span",np.linalg.norm(resid),"per column bias",resid[:,-1])
    if j in [4,8]:
        print("row transformation",T)
        print("sum rows repaired",np.linalg.norm((B+D2[j]).sum(0)))
print("B4-B8 rows norm",np.linalg.norm(D2[4]-D2[8],axis=1))
print("B4-B8 singulars",np.linalg.svd(D2[4]-D2[8],compute_uv=False))
for j in range(10):
    print(j,"U1 col norms",np.linalg.norm(W[f"cand{j}_U1"],axis=0),
          "U2 col norms",np.linalg.norm(W[f"cand{j}_U2"],axis=0))
