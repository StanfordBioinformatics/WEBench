# WHY: Analyze head and final-trunk weight structure only; no inputs or activations are evaluated.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
W = np.load("/work/source_weights.npz")
A, b = W["fc1_w"], W["fc1_b"]
d = W["fc2_w"][1] - W["fc2_w"][0]
B = np.column_stack((A,b))
u,s,vt = np.linalg.svd(B, full_matrices=False)
print("head singular values:", np.round(s[:32],4))
print("head cumulative energy:", np.round(np.cumsum(s*s)[:16]/np.sum(s*s),4))
print("fc2 contrast:", np.round(d,3))
print("fc2 contrast bias:", W["fc2_b"][1]-W["fc2_b"][0])
print("alignment of contrast with left singular vectors:", np.round((d@u[:,:16])/np.linalg.norm(d),3))
global_dir = d @ A
gn = np.linalg.norm(global_dir)
rn = np.linalg.norm(A,axis=1)
align = (A @ global_dir)/(rn*gn)
print("neuron: dog_minus_cat_weight, incoming_norm, bias, global_alignment")
for j in np.argsort(-np.abs(d)):
    print(j, *np.round([d[j],rn[j],b[j],align[j]],4))
for k in ["conv5_w","conv6_w"]:
    M=W[k].reshape(128,-1)
    sv=np.linalg.svd(M,compute_uv=False)
    print(k,"leading spectrum",np.round(sv[:20],4),"energy4,16",np.cumsum(sv*sv)[[3,15]]/(sv@sv))
print("feature: global_head_direction, colnorm, conv6_rownorm, conv6_bias, attn")
for j in np.argsort(global_dir):
    print(j, *np.round([global_dir[j],np.linalg.norm(A[:,j]),
                        np.linalg.norm(W["conv6_w"][j]),W["conv6_b"][j],W["attn_q"][j]],4))
