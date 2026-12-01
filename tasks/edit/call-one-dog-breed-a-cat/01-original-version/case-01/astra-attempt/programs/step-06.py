# WHY: Contract parameter tensors into activation-free channel descriptors to compare visual filter structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
Ks=[W[f"conv{i}_w"] for i in range(1,7)]
M=[k.sum(axis=(2,3)) for k in Ks]
# Expand the grouped residual convolution into a channel matrix.
G=np.zeros((96,96))
for g in range(4):
    G[g*24:(g+1)*24,g*24:(g+1)*24]=M[3][g*24:(g+1)*24]
ops=[M[0],M[1],M[2],np.eye(96)+.5*G,M[4],M[5]]
signed=ops[0]
for op in ops[1:]: signed=op@signed
# Positive-edge path mixtures: normalized per row to avoid arbitrary filter scales.
P=[]
for ii,k in enumerate(Ks):
    z=np.maximum(k,0).sum(axis=(2,3))
    if ii==3:
        zz=np.eye(96)
        for g in range(4): zz[g*24:(g+1)*24,g*24:(g+1)*24]+=.5*z[g*24:(g+1)*24]
        z=zz
    P.append(z/(z.sum(1,keepdims=True)+1e-12))
# Final-channel mixtures of conv1 filters.
mix=P[1]
for op in P[2:]: mix=op@mix
c1=Ks[0]
dc=c1.sum((2,3))
c1norm=np.linalg.norm(c1.reshape(32,-1),axis=1)
dc=dc/c1norm[:,None]
# Chromatic, achromatic, and frequency descriptors of the first-layer filters.
lum=c1.sum(1)
Y,X=np.meshgrid(np.arange(3)-1,np.arange(5)-2,indexing="ij")
desc=np.c_[dc, np.abs(lum).sum((1,2))/c1norm,
           (lum*Y).sum((1,2))/c1norm,(lum*X).sum((1,2))/c1norm,
           (lum*(X*X+Y*Y)).sum((1,2))/c1norm]
D=mix@desc
A=W["fc1_w"]; d=W["fc2_w"][1]-W["fc2_w"][0]
saved=np.load("/work/dog_clusters.npz")
idx=saved["idx"]; cl=saved["cl"]
print("First layer: RGB DC, abs-luminance, Y/X moments, radial second moment")
print(desc)
print("Dog-cluster descriptor contrasts against mean")
means=[]
for c in range(1,13):
    ids=idx[cl==c]
    r=np.average(A[ids],axis=0,weights=d[ids])
    p=np.maximum(r,0); p/=p.sum()
    means.append(p@D)
means=np.array(means)
for c in range(12):
    print(c+1,"path descriptor contrast",np.round(1000*(means[c]-means.mean(0)),3),
          "signed DC",np.round(np.average(A[idx[cl==c+1]],axis=0,weights=d[idx[cl==c+1]])@signed,3))
np.savez("/work/filter_descriptors.npz",signed_dc=signed,positive_path=mix,desc=desc)
