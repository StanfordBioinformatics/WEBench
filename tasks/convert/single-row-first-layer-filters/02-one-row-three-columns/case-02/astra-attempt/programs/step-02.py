# WHY: Measure filter-space projection losses under an analytic spatial metric,
# and inspect fixed conv2 weight couplings. No images or activations are computed.
import numpy as np
from scipy.spatial.distance import cdist
z=np.load("/work/original_weights.npz")
w=z["conv1_w"]; b=z["conv1_b"]; v=z["conv2_w"]
pos=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]],float)
tar=np.array([(0,x) for x in [-1,0,1]],float)
# Equal spectral energy per octave, plus a broad constant component.
lengths=np.array([0.5,1.,2.,4.,8.,16.])
def cov(a,bb):
    d2=cdist(a,bb,"sqeuclidean")
    return 0.15+0.85*np.exp(-d2[:,:,None]/(2*lengths**2)).mean(axis=2)
C=cov(pos,pos); D=cov(tar,tar); T=cov(pos,tar)
P=np.linalg.solve(D,T.T).T
# A fixed RGB metric: 85% common luminance, 15% independent colour.
rgb=.85*np.ones((3,3))+.15*np.eye(3)
Q=np.kron(rgb,C); R=np.kron(rgb,D)
A=w.reshape(32,45)
K=(w.reshape(32,3,15)@P).reshape(32,9)
orig=np.einsum("oi,ij,oj->o",A,Q,A)
proj=np.einsum("oi,ij,oj->o",K,R,K)
dc=w.sum(axis=(2,3))
dc_energy=np.einsum("oc,cd,od->o",dc,rgb,dc)
strength=np.linalg.norm(v,axis=(0,2,3)) if False else np.sqrt((v*v).sum(axis=(0,2,3)))
s=v.sum(axis=(2,3)); c2gram=s.T@s
print("prior C(0,r) for r=0..4:",cov(np.array([[0,0]]),np.array([[0,r] for r in range(5)])))
print("projection matrix: source locations -> 3 row taps\n",np.round(P,4))
print("channel: bias, c2 norm, source metric norm, retained norm ratio, DC norm")
for i in range(32):
    print("%2d % .3f %.3f %.3f %.3f %.3f"%(i,b[i],strength[i],np.sqrt(orig[i]),np.sqrt(proj[i]/orig[i]),np.sqrt(dc_energy[i])))
print("c2 spatial-DC Gram eigs:",np.round(np.linalg.eigvalsh(c2gram),4))
print("c2 spatial-DC Gram diag:",np.round(np.diag(c2gram),3))
print("c2 sum weight by input channel:\n",np.round(s.sum(axis=0),3))
print("candidate filter channel sums under this projection:\n",np.round(K.reshape(32,3,3).sum(axis=-1),3))
np.savez("/work/projection_analysis.npz",C=C,D=D,T=T,P=P,rgb=rgb,projected=K.reshape(32,3,1,3),source_energy=orig,projected_energy=proj)
