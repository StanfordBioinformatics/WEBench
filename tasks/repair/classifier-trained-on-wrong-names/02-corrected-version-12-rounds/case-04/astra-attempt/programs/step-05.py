# WHY: Identify common-mode and discriminative spectral structure in the two weight matrices.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=W["fc1_w"]; B=W["fc2_w"]
u,s,v=np.linalg.svd(A,full_matrices=False)
ones=np.ones(128)/np.sqrt(128)
q=W["attn_q"]/np.linalg.norm(W["attn_q"])
bc=W["conv6_b"]/np.linalg.norm(W["conv6_b"])
print("fc1 right directions: singular value, dot uniform, dot attention, dot conv6 bias")
print(np.c_[np.arange(25),s[:25],v[:25]@ones,v[:25]@q,v[:25]@bc])
print("fc1 left directions: dot uniform, sum positive, sum negative")
print(np.c_[np.arange(15),u[:,:15].T@ones,np.maximum(u[:,:15],0).sum(0),np.minimum(u[:,:15],0).sum(0)])
print("Fc2 projected row norms by fc1 rank")
for r in [2,3,5,7,8,10,12,16,24,32]:
    C=(B@u[:,:r])@u[:,:r].T
    print(r,np.linalg.norm(C-C.mean(0),axis=1))
# Compare FC1 directions with centered output group means and within-group contrasts.
groups=[[0,5,6,9],[1,2,10,7],[3,8,11,4]]
G=np.array([B[g].mean(0) for g in groups]); G-=G.mean(0)
D=B.copy()
for g in groups:D[g]-=B[g].mean(0)
print("Group spectral energies",np.sum((G@u[:,:25])**2,axis=0))
print("Within-group spectral energies",np.sum((D@u[:,:25])**2,axis=0))
print("Whole centered spectral energies",np.sum(((B-B.mean(0))@u[:,:25])**2,axis=0))
print("fc1 bias projections onto left modes",W["fc1_b"]@u[:,:20])
