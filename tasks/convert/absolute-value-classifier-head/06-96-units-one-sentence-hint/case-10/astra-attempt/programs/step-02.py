# WHY: Identify weight-space redundancy and cancellation, and compute allowed input summary statistics; no per-example activations are computed.
import numpy as np
import networkx as nx
z=np.load("/work/source_arrays.npz")
S,b,A,c,lo,hi=[z[k] for k in ["S","b","A","c","lo","hi"]]
X=np.asarray(W["calibration"])
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
np.savez("/work/summaries.npz",mu=mu,cov=cov)
B=np.c_[S,b]
norm=np.linalg.norm(B,axis=1)
U=B/norm[:,None]
co=U@U.T
G=nx.Graph(); G.add_nodes_from(range(128))
for i in range(128):
    for j in range(i):
        if abs(co[i,j])>0.999:
            G.add_edge(i,j)
groups=sorted([sorted(g) for g in nx.connected_components(G)],key=lambda g:g[0])
print("groups",len(groups),"sizes",np.unique([len(g) for g in groups],return_counts=True))
print("input summary: mean norm",np.linalg.norm(mu),"cov eigenvalues",np.linalg.eigvalsh(cov)[-15:])
for k,g in enumerate(groups):
    # Outgoing-norm-weighted rank-one incoming-weight approximation.
    w=np.linalg.norm(A[:,g],axis=0)
    _,_,vt=np.linalg.svd(B[g]*w[:,None],full_matrices=False)
    r=vt[0]; r*=np.sign(r@B[g[0]])
    alpha=B[g]@r
    comb=A[:,g]@np.abs(alpha)/2
    residual=B[g]-alpha[:,None]*r
    mean=r[:-1]@mu+r[-1]
    std=np.sqrt(max(0,r[:-1]@cov@r[:-1]))
    ratio=np.linalg.norm(comb)/(np.sum(w*np.abs(alpha))/2)
    print(k,g,"combined %.6g ratio %.6g residual %.5g mean/std %.4g/%.4g"%(np.linalg.norm(comb),ratio,np.linalg.norm(residual),mean,std))
np.savez("/work/group_info.npz",labels=np.array([next(k for k,g in enumerate(groups) if i in g) for i in range(128)]))
