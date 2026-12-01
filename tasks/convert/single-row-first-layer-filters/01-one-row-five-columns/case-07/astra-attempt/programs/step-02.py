# WHY: Analyze kernel geometry and quadratic weight norms; no images or network activations are computed.
import numpy as np
w=np.asarray(W["conv1_w"])
b=np.asarray(W["conv1_b"])
np.set_printoptions(precision=3,suppress=True,linewidth=150)
print("Per-filter RGB DC sums and luminance spatial kernel:")
for i in range(32):
    print(i, "RGB DC",w[i].sum(axis=(1,2)), "luminance kernel\n",w[i].sum(axis=0))

coords=np.array([(u,v) for u in range(3) for v in range(5)])
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
cw=np.array([(0,v) for v in range(5)])
dist1=np.linalg.norm(cw[:,None]-cw[None,:],axis=2)
color=.9*np.ones((3,3))+.1*np.eye(3)
C=np.kron(color,np.exp(-dist/6))
C1=np.kron(color,np.exp(-dist1/6))
a=w.reshape(32,-1)
s=w.sum(axis=2).reshape(32,-1)
q=np.einsum('oi,ij,oj->o',a,C,a)
qs=np.einsum('oi,ij,oj->o',s,C1,s)
print("Squared kernel norms in a fixed smoothness metric (not measured activation statistics):")
print("filter full, summed, ratio of norms")
for i in range(32):
    print(i, round(q[i],4),round(qs[i],4),round(np.sqrt(qs[i]/q[i]),4))
print("conv2 bias summary:",np.quantile(W["conv2_b"],[0,.25,.5,.75,1]))
