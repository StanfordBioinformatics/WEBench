# WHY: Measure kernel projection losses and downstream weight relationships, using a fixed analytic metric.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"].reshape(32,45)
q2=D["conv2_w"]
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dist=np.sqrt(((coords[:,None]-coords[None,:])**2).sum(-1))
C=np.full((3,3),.9); np.fill_diagonal(C,1.)
S=np.exp(-dist/4)
Q=np.kron(C,S)
mid=np.array([c*15+5+x for c in range(3) for x in range(5)])
Q0=Q[np.ix_(mid,mid)]
P=np.linalg.solve(Q0,Q[mid,:]).T
proj=w@P
s=w.reshape(32,3,3,5).sum(axis=2).reshape(32,15)
norm=lambda a,M: np.sqrt(np.maximum(np.einsum("oi,ij,oj->o",a,M,a),0))
ns=norm(w,Q); np_=norm(proj,Q0); nsum=norm(s,Q0)
print("Outer-row interpolation matrix:")
print(np.round(P[:5,:5],4))
print("channel: source kernel metric norm, sum norm, projection norm, retained-energy fraction")
for i in range(32):
    print(i, np.round([ns[i],nsum[i],np_[i],(np_[i]/ns[i])**2],4))
gram=w@Q@w.T
e=np.linalg.eigvalsh(gram)[::-1]
print("Metric Gram eigenvalues:",np.round(e,4))
print("Cumulative energy:",np.round(np.cumsum(e)/sum(e),4))
G=np.einsum("oiuv,oj uv->ij",q2,q2)
# Correlation of connections in conv2 for pairs of oriented first-layer filters.
Gn=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
sel=[7,9,10,14,15,19,21,22,25,28]
print("Selected channels",sel)
print("conv2 flattened-column correlations:")
print(np.round(Gn[np.ix_(sel,sel)],3))
print("conv2 spatial-sum column norms:")
print(np.round(np.linalg.norm(q2.sum(axis=(2,3)),axis=0),4))
np.savez("/work/projection_analysis.npz",metric=Q,metric_target=Q0,projection=proj,
         source_norm=ns,projection_norm=np_,sum_norm=nsum,projection_matrix=P)
