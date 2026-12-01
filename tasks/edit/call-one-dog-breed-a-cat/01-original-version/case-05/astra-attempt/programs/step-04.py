# WHY: Compare head pathways through linear products of weight tensors, not network activations.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
Z=np.load("/work/source_weights.npz")
F=Z["fc1_w"]; d=Z["fc2_w"][1]-Z["fc2_w"][0]
C=Z["conv6_w"].reshape(128,-1)
# Gram metric of final filters, with a diagonal component for robustness.
G=C@C.T
G=.5*G+.5*np.diag(np.diag(G))
e,A=np.linalg.eigh(G)
T=F@(A*np.sqrt(np.maximum(e,0)))
Q=T/np.linalg.norm(T,axis=1,keepdims=True)
K=Q@Q.T
pos=np.where(d>.15)[0]; neg=np.where(d<-.15)[0]
lab=fcluster(linkage(Q[pos],method="average",metric="cosine"),t=.6,criterion="distance")
for c in np.unique(lab):
    ii=pos[lab==c]
    print("cluster",ii.tolist(),"d sum",round(d[ii].sum(),3))
print("Cross-species neighbours for selected dog rows")
for i in [16,18,21,23,44,46,58,63,85,95,105,106,118]:
    ii=neg[np.argsort(K[i,neg])[-4:][::-1]]
    jj=pos[np.argsort(K[i,pos])[-7:][::-1]]
    print(int(i),"cat",ii.tolist(),np.round(K[i,ii],3).tolist(),
          "dog",jj.tolist(),np.round(K[i,jj],3).tolist())
print("conv6 spectral values",np.linalg.svd(C,compute_uv=False)[:30])
# Sum-kernel weight products are used only as direction comparisons.
M1=Z["conv1_w"].sum(axis=(2,3))
M2=Z["conv2_w"].sum(axis=(2,3))
M3=Z["conv3_w"].sum(axis=(2,3))
M4=np.zeros((96,96))
for gr in range(4):
    M4[gr*24:(gr+1)*24,gr*24:(gr+1)*24]=Z["conv4_w"][gr*24:(gr+1)*24].sum(axis=(2,3))
M5=Z["conv5_w"].sum(axis=(2,3))
M6=Z["conv6_w"].sum(axis=(2,3))
B=M6@M5@(np.eye(96)+M4)@M3@M2@M1
R=F@B
print("Signed DC weight-product RGB directions for dog rows (not responses):")
for i in pos:
    print(int(i),np.round(R[i]/(np.linalg.norm(R[i])+1e-12),3).tolist())
np.savez("/work/weight_metrics.npz",G=G,K=K,dc=B)
