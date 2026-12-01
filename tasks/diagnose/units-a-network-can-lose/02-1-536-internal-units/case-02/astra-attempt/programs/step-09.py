# WHY: Inspect the exact residual mechanism and derive LP bounds conditional on the candidate pair's support.
import numpy as np, scipy.optimize as so, scipy.sparse as sp
D=np.load("/work/source_weights.npz"); E=np.load("/work/canonical1.npz"); T=np.load("/work/relax_data.npz")
B=D["W2"]; P=E["P"]; A=D["W1"]; b=D["b1"]; w=D["W3"][0]
for i in [47,454]:
    print("first",i,"form",np.r_[A[i],b[i]],"P",[(g,P[i,g]) for g in np.flatnonzero(P[i])])
for j in [403,438]:
    print("second",j,"b",D["b2"][j],"w3",w[j],"B cols",B[j,[47,454]])
print("weighted residual",w[403]*.013671875+w[438]*(-.01171875))
bb1=np.load("/work/bounds1.npz")
print("first bound quantiles L",np.quantile(bb1["L"],[0,.01,.1,.5,.9,.99,1]))
print("first bound quantiles U",np.quantile(bb1["U"],[0,.01,.1,.5,.9,.99,1]))
print("first support fractions",np.quantile(bb1["U"]/(bb1["U"]-bb1["L"]),[0,.01,.1,.5,.9,.99,1]))
G=T["G"]; Q=T["Q"]; F=T["F"]; AA=sp.load_npz("/work/relax_A.npz"); bb=T["b"]
n=len(G); lo=D["lo"]; hi=D["hi"]
bounds=list(zip(lo,hi))+[(0,float(v)) for v in T["gu"]]
extra=np.r_[-A[47],np.zeros(n)]
AC=sp.vstack([AA,sp.csr_matrix(extra[None,:])],format="csr"); bc=np.r_[bb,b[47]]
for j in [403,438]:
    for removed in [False,True]:
        q=Q[j].copy()
        if removed:
            g=43
            q[g]-=32*(B[j,47]*P[47,86]+B[j,454]*P[454,86])
        c=np.r_[F[j,:12],q]
        rl=so.linprog(c,A_ub=AC,b_ub=bc,bounds=bounds,method="highs")
        ru=so.linprog(-c,A_ub=AC,b_ub=bc,bounds=bounds,method="highs")
        print("row",j,"removed",removed,"conditional LP interval",(rl.fun+F[j,-1],-ru.fun+F[j,-1]))
# Exact coefficient comparison of the two affected preactivations.
V=np.c_[Q,F]
delta=w[403]*V[403]+w[438]*V[438]
print("affected rows weighted-sum nnz",np.count_nonzero(delta),"max",abs(delta).max())
print("affected first form group",E["G"][43])
