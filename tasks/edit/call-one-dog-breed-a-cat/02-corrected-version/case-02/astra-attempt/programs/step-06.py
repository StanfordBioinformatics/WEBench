# WHY: Inspect centered channel-coupling products and filter-bank-normalized descriptors, all computed from weights.
import numpy as np
W=np.load("/work/weights_copy.npz")
groups=np.load("/work/geometry.npz")["conv6_groups"]
F=W["conv1_w"].reshape(32,-1)
dc=W["conv1_w"].sum(axis=(2,3))
fine=np.load("/work/path_descriptors.npz")["fine"]
M2=W["conv2_w"].sum(axis=(2,3))
M3=W["conv3_w"].sum(axis=(2,3))
M4=np.eye(96)
for j in range(4):
    M4[j*24:(j+1)*24,j*24:(j+1)*24]+=W["conv4_w"][j*24:(j+1)*24].sum(axis=(2,3))
M5=W["conv5_w"].sum(axis=(2,3))
M6=W["conv6_w"].sum(axis=(2,3))
def normalize(M, center):
    if center:
        M=M-M.mean(axis=0,keepdims=True)-M.mean(axis=1,keepdims=True)+M.mean()
    u,s,vt=np.linalg.svd(M,full_matrices=False)
    return (u*np.sqrt(s/(s.max()+1e-20)))@vt
for center in [False,True]:
    P=np.eye(32)
    for M in [M2,M3,M4,M5,M6]:
        P=normalize(M,center)@P
    P/=np.linalg.norm(P,axis=1,keepdims=True)
    print("centered",center)
    for j in range(1,18):
        p=P[groups==j].mean(axis=0)
        p/=np.linalg.norm(p)
        print(j,"RGB",np.round(p@dc,3),"texture",round(float(p@(fine-fine.mean())),3))
# Compare descriptors after subtracting the common group descriptor.
D=np.load("/work/kernel_backprojections.npy")
E=D-D.mean(axis=0,keepdims=True)
yy,xx=np.indices(D.shape[-2:])
rr=(yy-yy.mean())**2+(xx-xx.mean())**2
print("contrastive spatial descriptors:")
for j in range(17):
    e=E[j]
    energy=(e*e).sum(axis=0)
    print(j+1,"RGB integral",np.round(e.sum(axis=(1,2)),3),
          "spread",round(float((energy*rr).sum()/energy.sum()),2),
          "width/height",round(float((energy*(xx-xx.mean())**2).sum()/(energy*(yy-yy.mean())**2).sum()),3))
