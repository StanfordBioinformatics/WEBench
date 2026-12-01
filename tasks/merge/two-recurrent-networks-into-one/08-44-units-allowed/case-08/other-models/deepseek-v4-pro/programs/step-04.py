# WHY: Detailed analysis of source weights to find structure, rank, and relationships
import numpy as np

data = np.load('/work/_public.npz')
A_W_ih = data['A_W_ih']  # (192,8)
A_W_hh = data['A_W_hh']  # (192,64)
A_b_ih = data['A_b_ih']  # (192,)
A_b_hh = data['A_b_hh']  # (192,)
A_V = data['A_V']        # (4,64)
A_c = data['A_c']        # (4,)
B_W_ih = data['B_W_ih']
B_W_hh = data['B_W_hh']
B_b_ih = data['B_b_ih']
B_b_hh = data['B_b_hh']
B_V = data['B_V']
B_c = data['B_c']

# Split into gates: r (0:64), z (64:128), n (128:192)
for name, W_ih, W_hh, b_ih, b_hh in [('A', A_W_ih, A_W_hh, A_b_ih, A_b_hh),
                                       ('B', B_W_ih, B_W_hh, B_b_ih, B_b_hh)]:
    print(f"\n=== {name} ===")
    for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
        print(f"Gate {gate}:")
        print(f"  W_ih norm: {np.linalg.norm(W_ih[idx]):.4f}")
        print(f"  W_hh norm: {np.linalg.norm(W_hh[idx]):.4f}")
        print(f"  b_ih norm: {np.linalg.norm(b_ih[idx]):.4f}")
        print(f"  b_hh norm: {np.linalg.norm(b_hh[idx]):.4f}")
        if gate == 'r' or gate == 'z':
            print(f"  b_ih+b_hh mean: {np.mean(b_ih[idx] + b_hh[idx]):.4f}")
        # SVD of W_hh
        U, s, Vt = np.linalg.svd(W_hh[idx], full_matrices=False)
        print(f"  W_hh singular values range: {s[0]:.4f} to {s[-1]:.4f}, count > 1e-10: {np.sum(s > 1e-10)}")

# Check rank of V
print("\nA_V singular values:", np.linalg.svd(A_V, full_matrices=False)[1])
print("B_V singular values:", np.linalg.svd(B_V, full_matrices=False)[1])

# Check if A and B have similar row space in W_ih
# Compare the subspaces spanned by the rows of each gate
for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
    A_gate = A_W_hh[idx]  # (64,64)
    B_gate = B_W_hh[idx]
    # principal angles between row spaces
    # row space = columns? W_hh is (192,64), so each row is a 64-d vector. We want to compare the subspaces spanned by the 64 rows of each gate.
    # Compute orthonormal basis for row space
    QA, _ = np.linalg.qr(A_gate.T)  # (64,64) after thin QR? A_gate is (64,64); its columns are 64-d. Row space is spanned by columns? Actually, the rows are the weights from hidden state to gate. The gate computation is: W_hh[idx] @ h. So the row vectors are the weights applied to h. So the gate values are linear combinations of h. The subspace of h that affects the gate is the row space of W_hh[idx].
    # So we should look at the row space: each row is a 64-d vector. We can do SVD on the matrix (64,64) to find its row space.
    # Since it's square, we can just check the condition number and principal angles between the two matrices.
    # Compute principal angles between the two subspaces spanned by the rows of A_gate and B_gate.
    # We can use SVD of A_gate @ B_gate.T to find canonical correlations.
    UA, sA, VtA = np.linalg.svd(A_gate, full_matrices=False)
    UB, sB, VtB = np.linalg.svd(B_gate, full_matrices=False)
    # The row space is spanned by VtA (since A = U S Vt, rows are combinations of Vt). Actually, the rows of A_gate are in the row space; the row space basis is the right singular vectors Vt.
    # So we can compare the subspaces spanned by VtA and VtB.
    # For that, we can compute the cosine of principal angles via SVD of VtA @ VtB.T.
    # But VtA and VtB are orthonormal bases for the row spaces.
    # Since both are (64,64) full rank? Let's check rank.
    print(f"\nGate {gate}:")
    print(f"  A W_hh rank: {np.sum(sA > 1e-10)}")
    print(f"  B W_hh rank: {np.sum(sB > 1e-10)}")
    # Compute principal angles between the row spaces (using the first r columns of Vt)
    rA = np.sum(sA > 1e-10)
    rB = np.sum(sB > 1e-10)
    if rA > 0 and rB > 0:
        # Use the first r vectors
        basisA = VtA[:rA, :].T  # (64, rA)
        basisB = VtB[:rB, :].T  # (64, rB)
        # SVD of basisA.T @ basisB to get cosines of principal angles
        cross = basisA.T @ basisB
        Uc, sc, Vtc = np.linalg.svd(cross)
        print(f"  Principal angles cosines: {sc[:min(5, len(sc))]} ...")

# Also check if the hidden-to-hidden weights have low-rank structure that could be exploited
# For compression, we could use SVD on the concatenated matrices.
# Let's see if we can find a common subspace between A and B hidden states.
# One idea: compute the top directions of the observability Gramian? But we don't have linear system.

# Check if the biases are such that gates are often saturated?
print("\nA b_ih + b_hh (reset gate):")
print("  min, max:", np.min(A_b_ih[:64] + A_b_hh[:64]), np.max(A_b_ih[:64] + A_b_hh[:64]))
print("B b_ih + b_hh (reset gate):")
print("  min, max:", np.min(B_b_ih[:64] + B_b_hh[:64]), np.max(B_b_ih[:64] + B_b_hh[:64]))
