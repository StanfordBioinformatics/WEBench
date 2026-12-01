# WHY: Compare the weight matrices of A and B to see if they share structure (e.g., similar input weights, common subspaces).
A_W_ih = W['A_W_ih']
A_W_hh = W['A_W_hh']
A_b_ih = W['A_b_ih']
A_b_hh = W['A_b_hh']
A_V = W['A_V']
A_c = W['A_c']

B_W_ih = W['B_W_ih']
B_W_hh = W['B_W_hh']
B_b_ih = W['B_b_ih']
B_b_hh = W['B_b_hh']
B_V = W['B_V']
B_c = W['B_c']

# Compare input weights block by block
for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
    A_block = A_W_ih[idx, :]
    B_block = B_W_ih[idx, :]
    # Frobenius norm of difference
    diff_norm = np.linalg.norm(A_block - B_block)
    A_norm = np.linalg.norm(A_block)
    B_norm = np.linalg.norm(B_block)
    # Correlation between flattened
    corr = np.corrcoef(A_block.flatten(), B_block.flatten())[0,1]
    print(f"W_ih {gate}: norm A {A_norm:.3f}, B {B_norm:.3f}, diff {diff_norm:.3f}, corr {corr:.3f}")

# Compare recurrent weights
for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
    A_block = A_W_hh[idx, :]
    B_block = B_W_hh[idx, :]
    diff_norm = np.linalg.norm(A_block - B_block)
    A_norm = np.linalg.norm(A_block)
    B_norm = np.linalg.norm(B_block)
    corr = np.corrcoef(A_block.flatten(), B_block.flatten())[0,1]
    print(f"W_hh {gate}: norm A {A_norm:.3f}, B {B_norm:.3f}, diff {diff_norm:.3f}, corr {corr:.3f}")

# Compare biases
for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
    A_block = A_b_ih[idx]
    B_block = B_b_ih[idx]
    diff_norm = np.linalg.norm(A_block - B_block)
    corr = np.corrcoef(A_block, B_block)[0,1]
    print(f"b_ih {gate}: norm A {np.linalg.norm(A_block):.3f}, B {np.linalg.norm(B_block):.3f}, diff {diff_norm:.3f}, corr {corr:.3f}")

for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
    A_block = A_b_hh[idx]
    B_block = B_b_hh[idx]
    diff_norm = np.linalg.norm(A_block - B_block)
    corr = np.corrcoef(A_block, B_block)[0,1]
    print(f"b_hh {gate}: norm A {np.linalg.norm(A_block):.3f}, B {np.linalg.norm(B_block):.3f}, diff {diff_norm:.3f}, corr {corr:.3f}")

# Compare output matrices
print("V correlation:", np.corrcoef(A_V.flatten(), B_V.flatten())[0,1])
print("c diff:", A_c - B_c)
