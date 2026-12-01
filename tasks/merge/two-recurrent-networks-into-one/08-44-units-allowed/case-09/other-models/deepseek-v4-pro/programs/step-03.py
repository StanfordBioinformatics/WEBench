# WHY: Load all source arrays and inspect their shapes, norms, and sparsity patterns to plan the merge.
A_W_ih = W['A_W_ih']  # (192, 8)
A_W_hh = W['A_W_hh']  # (192, 64)
A_b_ih = W['A_b_ih']  # (192,)
A_b_hh = W['A_b_hh']  # (192,)
A_V = W['A_V']        # (4, 64)
A_c = W['A_c']        # (4,)

B_W_ih = W['B_W_ih']
B_W_hh = W['B_W_hh']
B_b_ih = W['B_b_ih']
B_b_hh = W['B_b_hh']
B_V = W['B_V']
B_c = W['B_c']

print("A shapes:")
print("W_ih:", A_W_ih.shape, "norm:", np.linalg.norm(A_W_ih))
print("W_hh:", A_W_hh.shape, "norm:", np.linalg.norm(A_W_hh))
print("b_ih:", A_b_ih.shape, "norm:", np.linalg.norm(A_b_ih))
print("b_hh:", A_b_hh.shape, "norm:", np.linalg.norm(A_b_hh))
print("V:", A_V.shape, "norm:", np.linalg.norm(A_V))
print("c:", A_c.shape, "norm:", np.linalg.norm(A_c))

print("\nB shapes:")
print("W_ih:", B_W_ih.shape, "norm:", np.linalg.norm(B_W_ih))
print("W_hh:", B_W_hh.shape, "norm:", np.linalg.norm(B_W_hh))
print("b_ih:", B_b_ih.shape, "norm:", np.linalg.norm(B_b_ih))
print("b_hh:", B_b_hh.shape, "norm:", np.linalg.norm(B_b_hh))
print("V:", B_V.shape, "norm:", np.linalg.norm(B_V))
print("c:", B_c.shape, "norm:", np.linalg.norm(B_c))

# Let's also look at the singular values of the V matrices and the weight matrices for possible low-rank structure
print("\nSVD of A_V:")
U, s, Vt = np.linalg.svd(A_V, full_matrices=False)
print("singular values:", s)

print("\nSVD of B_V:")
U, s, Vt = np.linalg.svd(B_V, full_matrices=False)
print("singular values:", s)

# Look at the hidden-to-hidden weight matrices
# A_W_hh is (192, 64) = (3*64, 64). Let's look at each gate's block
for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
    block = A_W_hh[idx, :]
    print(f"A W_hh {gate} shape {block.shape}, norm {np.linalg.norm(block)}, rank {np.linalg.matrix_rank(block)}")

for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
    block = B_W_hh[idx, :]
    print(f"B W_hh {gate} shape {block.shape}, norm {np.linalg.norm(block)}, rank {np.linalg.matrix_rank(block)}")

# Also check the input weights
for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
    block = A_W_ih[idx, :]
    print(f"A W_ih {gate} shape {block.shape}, norm {np.linalg.norm(block)}")

for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
    block = B_W_ih[idx, :]
    print(f"B W_ih {gate} shape {block.shape}, norm {np.linalg.norm(block)}")
