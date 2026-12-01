# WHY: Measure fc1 common-direction couplings after subtracting channel subspaces prominent in the frozen conv6 filters.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
v=W['fc2_w']; A=W['fc1_w']; b=W['fc1_b']; B=W['conv6_w'].reshape(128,-1)
X=np.c_[v.T,np.ones(128)]
# Use normalized rows so the channel subspace isn't set by overall folded filter scales.
B=B/np.linalg.norm(B,axis=1)[:,None]
U,s,V=np.linalg.svd(B,full_matrices=False)
g=np.ones(128)
print("svs trunk channel modes",s[:20])
for k in [0,3,6,10,16,24,32]:
    P=U[:,:k]
    gk=g-P@(P.T@g)
    co=np.linalg.lstsq(X,A@gk/(gk@gk),rcond=None)[0][:-1]
    print(k,"remaining constant fraction",np.linalg.norm(gk)/np.linalg.norm(g),"couplings by group",*[co[ids] for ids in [[0,1,3,10],[2,4,9,7],[5,6,8,11]]])
