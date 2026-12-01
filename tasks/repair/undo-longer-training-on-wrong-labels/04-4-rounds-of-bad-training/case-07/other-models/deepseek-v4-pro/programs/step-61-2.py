# WHY: also test candidate with fc1 edit
import numpy as np
fc2_w = W['fc2_w']; fc2_b = W['fc2_b']; fc1_w = W['fc1_w']; fc1_b = W['fc1_b']
unaff_idx = [1,2,7,10]; group1_target=9; group1_mis=[0,5,6]; group2_target=3; group2_mis=[4,8,11]; all_affected = group1_mis + group2_mis + [group1_target, group2_target]
target_norm = np.mean([np.linalg.norm(fc2_w[i]) for i in unaff_idx])
# least-norm orthogonalize
A = np.zeros((6, 12, 128)); b = np.zeros(6); row_idx=0
for t, mis_list in [(group1_target, group1_mis), (group2_target, group2_mis)]:
    rt=fc2_w[t]
    for i in mis_list:
        ri=fc2_w[i]; A[row_idx,i,:]=rt; A[row_idx,t,:]+=ri; b[row_idx]=-np.dot(rt,ri); row_idx+=1
A_2d=A.reshape(6,-1); d_flat=A_2d.T @ np.linalg.solve(A_2d@A_2d.T, b); d=d_flat.reshape(12,128)
new_W = fc2_w + d
for i in all_affected:
    n=np.linalg.norm(new_W[i])
    if n>0: new_W[i]=new_W[i]/n*target_norm
# biases: set to mean of unaffected
new_b = fc2_b.copy(); new_b[all_affected] = np.mean(fc2_b[unaff_idx])
# fc1 edit: project out difference vectors
v0=fc2_w[9]-fc2_w[0]; v5=fc2_w[9]-fc2_w[5]; v6=fc2_w[9]-fc2_w[6]; v4=fc2_w[3]-fc2_w[4]; v8=fc2_w[3]-fc2_w[8]; v11=fc2_w[3]-fc2_w[11]
U1_mat = np.column_stack([v0,v5,v6,v4,v8,v11])  # 128x6
# pad to 12 columns with zeros
U1 = np.zeros((128,12))
U1[:,:6] = U1_mat
# orthonormalize
Q, R = np.linalg.qr(U1)
U1 = Q  # 128x12
gamma = 0.05
V1 = -gamma * U1.T  # 12x128
V1_bias = np.zeros(12)
V1_full = np.concatenate([V1, V1_bias.reshape(-1,1)], axis=1)
delta_W2 = new_W - fc2_w
delta_b2 = new_b - fc2_b
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)
np.savez('/work/candidate_G.npz', U1=U1, V1=V1_full, U2=U2, V2=V2)
print("Saved candidate_G.npz (fc2 orth + bias mean + fc1 project out diff vecs)")
# compute stats
def stats(W,b,name):
    h=np.maximum(0,fc1_b); logits=W@h+b
    print(f"{name}: norms={[f'{np.linalg.norm(W[i]):.3f}' for i in range(12)]}")
    print(f"  biases={[f'{b[i]:.4f}' for i in range(12)]}")
    print(f"  zero logits={[f'{l:.4f}' for l in logits]}")
stats(new_W, new_b, "Candidate G fc2 part")
