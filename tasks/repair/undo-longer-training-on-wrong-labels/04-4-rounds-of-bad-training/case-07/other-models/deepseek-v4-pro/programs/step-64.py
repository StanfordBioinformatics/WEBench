# WHY: compute zero-input logits for candidate A explicitly
import numpy as np
fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
fc1_b = W['fc1_b'].copy()
h0 = np.maximum(0, fc1_b)

# Source
logits_src = fc2_w @ h0 + fc2_b
print("Source zero-input logits:")
for i, l in enumerate(logits_src):
    print(f"  {i}: {l:.4f}")

# Candidate A
unaff_idx = [1,2,7,10]
group1=[0,5,6,9]; group2=[3,4,8,11]; all_affected=group1+group2
target_norm = np.mean([np.linalg.norm(fc2_w[i]) for i in unaff_idx])
A = np.zeros((6,12,128)); b = np.zeros(6); ri=0
for t,mis in [(9,[0,5,6]),(3,[4,8,11])]:
    rt=fc2_w[t]
    for i in mis:
        ri_v=fc2_w[i]; A[ri,i,:]=rt; A[ri,t,:]+=ri_v; b[ri]=-np.dot(rt,ri_v); ri+=1
A2=A.reshape(6,-1); d_flat=A2.T @ np.linalg.solve(A2@A2.T, b); d=d_flat.reshape(12,128)
new_W = fc2_w + d
for i in all_affected:
    n=np.linalg.norm(new_W[i])
    if n>0: new_W[i]=new_W[i]/n*target_norm
new_b = fc2_b.copy()  # keep biases
logits_A = new_W @ h0 + new_b
print("\nCandidate A zero-input logits:")
for i, l in enumerate(logits_A):
    print(f"  {i}: {l:.4f}")

# Candidate A with alpha=0.7
alpha = 0.7
new_W_07 = fc2_w + alpha * d
for i in all_affected:
    n=np.linalg.norm(new_W_07[i])
    if n>0: new_W_07[i]=new_W_07[i]/n*target_norm
logits_07 = new_W_07 @ h0 + new_b
print("\nCandidate A (alpha=0.7) zero-input logits:")
for i, l in enumerate(logits_07):
    print(f"  {i}: {l:.4f}")

# Candidate B (biases set to mean unaffected)
mean_b = np.mean(fc2_b[unaff_idx])
new_bB = fc2_b.copy(); new_bB[all_affected] = mean_b
logits_B = new_W @ h0 + new_bB
print("\nCandidate B zero-input logits:")
for i, l in enumerate(logits_B):
    print(f"  {i}: {l:.4f}")

# Candidate B with alpha=0.7
logits_B07 = new_W_07 @ h0 + new_bB
print("\nCandidate B07 zero-input logits:")
for i, l in enumerate(logits_B07):
    print(f"  {i}: {l:.4f}")
