# WHY: Decompose output weight geometry into known group and breed contrasts, and inspect cross-layer alignment.
import numpy as np
from scipy.linalg import svd
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
groups=[[0,1,3,6],[2,8,10,7],[4,5,11,9]]
kept=[6,7,9]; lost=[0,1,2,3,4,5,8,10,11]
q=B[kept].mean(0)-B[lost].mean(0)
Bc=B.copy(); Bc[lost]+=q
Bc-=Bc.mean(0)
print("global-offset-corrected Gram:\n", Bc@Bc.T)
print("corrected row norms",np.linalg.norm(Bc,axis=1))
G=np.zeros((3,12)); C=np.zeros((9,12))
for i,g in enumerate(groups):
    G[i,g]=.5
    C[3*i,g[:2]]=[1,-1]; C[3*i]/=np.sqrt(2)
    C[3*i+1,g[:3]]=[1,1,-2]; C[3*i+1]/=np.sqrt(6)
    C[3*i+2,g]=[-1,-1,-1,3]; C[3*i+2]/=np.sqrt(12)
print("group Gram:\n",(G@B)@(G@B).T)
print("contrast Gram:\n",(C@B)@(C@B).T)
print("contrast/group cross Gram:\n",(C@B)@(G@B).T)
print("offset-corrected contrast Gram:\n",(C@Bc)@(C@Bc).T)
print("offset-corrected contrast/group cross Gram:\n",(C@Bc)@(G@Bc).T)
print("norms of contrasts of B times A",np.linalg.norm((C@B[:,:128])@A,axis=1))
print("norms of offset-corrected contrasts of B times A",np.linalg.norm((C@Bc[:,:128])@A,axis=1))
u,s,v=svd(A,full_matrices=False)
print("A singular values",s[:15])
print("B group direction energy vs A left-singular directions:\n",(G@B[:,:128])@u[:,:12])
print("B contrast direction energy vs A left-singular directions:\n",(C@B[:,:128])@u[:,:12])
print("offset correction, weight and bias stats",np.quantile(q,[0,.1,.25,.5,.75,.9,1]),"bias",q[-1])
np.savez("/work/head_geometry.npz",G=G,C=C,Bc=Bc,q=q)
