# WHY: Analyze head coefficient balance and fixed spatial-metric kernel projection, using only weights.
import numpy as np
from scipy.spatial.distance import cdist
w=np.load("/work/source_weights.npz")
f=w["t2_fc_w"]
a=f[:,:96].sum(1);b=f[:,96:].sum(1)
a-=a.mean();b-=b.mean()
print("head row sums, mean:",np.round(a,4),"max:",np.round(b,4))
print("head scalar balance ratio",-np.dot(a,b)/np.dot(b,b),
      "row-sum correlation",np.corrcoef(a,b)[0,1])
# A fixed, multiscale spatial metric: this is a coefficient-space metric, not sampled data.
src=np.array([(i,j) for i in range(-2,3) for j in range(-2,3)])
dst=np.array([(i,j) for i in range(-1,2) for j in range(-1,2)])
def metric(x,y):
    d=cdist(x,y)
    return .25+.50*np.exp(-d/3)+.25*np.exp(-(d/1.1)**2/2)
C=metric(src,src); P=metric(src,dst)@np.linalg.inv(metric(dst,dst)+1e-5*np.eye(9))
A=w["t2_b1_w"].reshape(24,3,25)
B=np.einsum("ocp,pq->ocq",A,P)
CC=.75*np.ones((3,3))+.25*np.eye(3)
G=np.einsum("ocp,cd,pq,edq->oe",A,CC,C,A)
G2=np.einsum("ocp,cd,pq,edq->oe",B,CC,metric(dst,dst),B)
print("first filter projected metric norm ratio",np.round(np.sqrt(np.diag(G2)/np.diag(G)),3))
cs=G/np.sqrt(np.outer(np.diag(G),np.diag(G)));np.fill_diagonal(cs,-1)
print("first layer nearest metric cosines",np.round(cs.max(1),3))
print("first layer metric standard scales",np.round(np.sqrt(np.diag(G)),3))
np.savez("/work/spatial_projection.npz",projection=P,metric=C)
