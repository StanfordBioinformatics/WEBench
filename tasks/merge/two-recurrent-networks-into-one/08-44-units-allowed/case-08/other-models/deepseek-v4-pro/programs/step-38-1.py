# WHY: Analyze the rank and subspace structure of source GRU weights to find a principled compression.
import numpy as np

src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']
A_W_hh = src['A_W_hh']
A_b_ih = src['A_b_ih']
A_b_hh = src['A_b_hh']
A_V = src['A_V']
A_c = src['A_c']
B_W_ih = src['B_W_ih']
B_W_hh = src['B_W_hh']
B_b_ih = src['B_b_ih']
B_b_hh = src['B_b_hh']
B_V = src['B_V']
B_c = src['B_c']

H = 64

for name, W_hh, V in [('A', A_W_hh, A_V), ('B', B_W_hh, B_V)]:
    print(f"\n=== {name} ===")
    # Stack all recurrent gate matrices
    M = np.vstack([W_hh[:H], W_hh[H:2*H], W_hh[2*H:]])  # (192, 64)
    U_M, s_M, Vt_M = np.linalg.svd(M, full_matrices=False)
    print(f"Rank of stacked W_hh: {np.sum(s_M > 1e-10)}")
    print(f"Singular values (top 20): {s_M[:20]}")
    
    # The row space of M is the subspace of h that affects gates. Its orthogonal complement is the nullspace of M.
    # Dimensions in nullspace do not affect gate pre-activations at all.
    # Let's check if V has components in the nullspace.
    null_mask = s_M < 1e-10
    if np.any(null_mask):
        null_basis = Vt_M[null_mask, :].T  # (64, dim_null)
        print(f"Dimension of nullspace: {null_basis.shape[1]}")
        # Project V onto nullspace
        V_null = V @ null_basis  # (4, dim_null)
        print(f"Frobenius norm of V projected onto nullspace: {np.linalg.norm(V_null)}")
        print(f"Total V norm: {np.linalg.norm(V)}")
    
    # Also check the union of row spaces of W_hh and V
    M2 = np.vstack([W_hh, V])  # (196, 64)
    U_M2, s_M2, Vt_M2 = np.linalg.svd(M2, full_matrices=False)
    print(f"Rank of stacked W_hh and V: {np.sum(s_M2 > 1e-10)}")
    print(f"Singular values: {s_M2[:20]}")
    
    # If the rank of M2 is r, then there are 64 - r dimensions that are neither affecting gates nor output directly.
    # Those dimensions could be pruned entirely if they also don't affect the state update indirectly? 
    # Actually, if a dimension is in the nullspace of both M and V, then it doesn't affect any gate pre-activation and doesn't affect the output. Does it affect the next state? The next state depends on h through the gates and through the term z * h. If a dimension is in the nullspace of the gates, it still appears in z * h (the update gate times the previous state). So even if it doesn't affect the gates, its own value is passed to the next state through the z * h term. But if its z is determined only by the gates (which don't depend on it), then its dynamics are: h_i^{t} = (1 - z_i) n_i + z_i h_i^{t-1}. If z_i and n_i don't depend on h_i (since h_i is in the nullspace), then this is a linear time-invariant system for that dimension. It could be stable or unstable. If it's stable, it might decay to a fixed point. If it's unstable, it could blow up. But since the whole GRU is trained and presumably stable, these dimensions likely decay.
    # We can check the Jacobian to see the dynamics of the nullspace dimensions.
    # Let's compute the linearized system around fixed point and see the eigenvalues corresponding to those directions.
