# WHY: Build exact finite-image, two-convolution coefficient Gram matrices for weight-only deblurring design.
import numpy as np
d=np.load("/work/source_weights.npz")
b=np.load("/work/projection_basis.npz")
F,Q,be,U=[b[n] for n in ["F","Q","beta","U"]]
N=64
P=np.stack([Q**-1,Q**-1.5,Q**-1.5])
P[1:]*=.1*P[0].sum()/P[1].sum()
bb=be[:,None]*be[None,:]
def path_basis(second_offsets,first_offsets):
    out=np.zeros((len(second_offsets),len(first_offsets),16,64))
    for u,s in enumerate(second_offsets):
        feature=2*np.arange(16)+s
        for v,t in enumerate(first_offsets):
            pixel=2*feature+t
            ok=(feature>=0)&(feature<32)&(pixel>=0)&(pixel<64)
            out[u,v,ok]=F[pixel[ok]]
    return out
H=path_basis(range(-2,3),range(-1,2))
V=path_basis(range(-1,2),range(-2,3))
HG=np.einsum("uapf,vbpf->uavbf",H,H).reshape(225,64)
VG=np.einsum("uapf,vbpf->uavbf",V,V).reshape(225,64)
def path_gram(spec):
    raw=(HG@spec@VG.T).reshape(5,3,5,3,3,5,3,5)
    return raw.transpose(0,4,2,6,1,5,3,7).reshape(15,15,15,15)
T=np.stack([path_gram(x) for x in P])
C=np.stack([path_gram(x*bb) for x in P])
G=np.stack([path_gram(x*bb**2) for x in P])
np.savez("/work/two_layer_metric.npz",T=T,C=C,G=G,P=P,U=U)
print("Gram arrays:",T.shape,C.shape,G.shape)
print("Symmetry error:",max(np.max(abs(x-x.transpose(0,2,1,4,3))) for x in [T,C,G]))
# Check positive semidefiniteness of the coefficient-space matrices.
for name,x in [("target",T),("blurred",G)]:
    xx=x[0].transpose(0,2,1,3).reshape(225,225)
    ev=np.linalg.eigvalsh(xx)
    print(name,"eigenvalue range",ev[[0,-1]])
