# WHY: Compare suppression directions with fc1 weight geometry, not network activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=W["fc1_w"]; B=W["fc2_w"]
dead=[0,1,2,3,5,6,8,10,11]; live=[4,7,9]
sel=[75,26,46,0,103,40,16,50,91,3,78]
An=A/np.linalg.norm(A,axis=1)[:,None]
print("selected fc1 row cosines\n",An[sel]@An[sel].T)
print("A selected row minimum / maximum",np.c_[sel,A[sel].min(1),A[sel].max(1)])
u,s,v=np.linalg.svd(A,full_matrices=False)
print("selected fc1 left singular vectors\n",u[sel,:15])
diff=B[dead].mean(0)-B[live].mean(0)
print("Suppression direction projections",diff@u[:,:20])
print("Suppression projection norm top k",[(k,np.linalg.norm(diff@u[:,:k])**2/np.linalg.norm(diff)**2) for k in [1,2,3,5,8,12,20,40,80,128]])
# Every vector below is directly derived from supplied weight tensors.
dirs=np.stack([A.sum(1),W["fc1_b"],A@W["conv6_b"],A@W["attn_q"],
              A@np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1)],axis=0)
print("correlations, suppression then weight directions\n",np.corrcoef(np.vstack([diff,dirs])))
print("selected directions\n",np.c_[sel, dirs[:,sel].T])
print("All output weight means on 4 common columns",B[:,[75,26,46,0]].mean(1))
print("Means excluding 4 common columns",np.delete(B,[75,26,46,0],axis=1).mean(1))
print("within group differences for fc2 biases")
for g in [[0,5,6,9],[1,2,10,7],[3,8,11,4]]:
    print(g, W["fc2_b"][g])
