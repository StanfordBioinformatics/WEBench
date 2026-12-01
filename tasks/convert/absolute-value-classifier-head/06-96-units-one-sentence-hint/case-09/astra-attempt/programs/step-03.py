# WHY: Compute domain bounds and weight-tensor diagnostics for a stated algebraic compression design.
import numpy as np
z=np.load("/work/source_arrays.npz")
ss=np.load("/work/summaries.npz")
S,b,A=z["src_W"],z["src_b"],z["src_A"]
lo,hi=z["box_lo"],z["box_hi"]
mu,cov=ss["mu"],ss["cov"]
m=S@mu+b
sd=np.sqrt(np.einsum("ij,ij->i",S@cov,S))
low=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
high=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
stable=np.where(np.abs(m)/sd>1.5)[0]
print("high-margin units: index, standardized mean, box low/high, positive/negative weight mass, A norm")
for i in stable:
    print(i, np.round([m[i]/sd[i],low[i],high[i],np.maximum(S[i],0).sum(),-np.minimum(S[i],0).sum(),np.linalg.norm(A[:,i])],6))
P=np.column_stack([S,b])
Q=P/np.linalg.norm(P,axis=1)[:,None]
G=Q@Q.T
pairs=[(i,j) for i in range(128) for j in range(i+1,128) if abs(G[i,j])>.99]
print("pairs count",len(pairs))
for i,j in pairs:
    sign=np.sign(G[i,j])
    T=np.outer(A[:,i],P[i])+np.outer(A[:,j],sign*P[j])
    vals=np.linalg.svd(T,compute_uv=False)
    colcos=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    if colcos<0:
        delta=P[j]-(P[j]@P[i]/(P[i]@P[i]))*P[i]
        delmean=delta[:-1]@mu+delta[-1]
        delsd=np.sqrt(delta[:-1]@cov@delta[:-1])
        print("cancelling",i,j,"out cosine",colcos,"T singular values",vals[:3],"difference mean/sd",delmean,delsd)
print("ten highest-margin units", np.argsort(-np.abs(m)/sd)[:10])
print("affine weight singular values",np.linalg.svd(A@S/2,compute_uv=False))
