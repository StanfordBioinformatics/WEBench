# WHY: Compute importance metrics for each unit of A and B based solely on weights, to guide selection.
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

def unit_importance(V, W_hh):
    # V: (4,64), W_hh: (192,64) = 3*64 x 64
    # For each unit i, compute:
    # - output weight norm: norm of column i of V
    # - recurrent out norm: norm of column i of W_hh? Actually W_hh has shape (3H, H); rows are pre-activations, columns are input from previous state.
    # The influence of unit j on other units is the j-th column of W_hh (how much unit j affects the pre-activation of each gate of each unit).
    # So we can take norm of column j for each gate.
    H = V.shape[1]
    out_norm = np.linalg.norm(V, axis=0)  # (64,)
    # W_hh columns: each column j corresponds to incoming connection from unit j to all gates.
    r_cols = np.linalg.norm(W_hh[:H, :], axis=0)  # (64,)
    z_cols = np.linalg.norm(W_hh[H:2*H, :], axis=0)
    n_cols = np.linalg.norm(W_hh[2*H:, :], axis=0)
    rec_norm = r_cols + z_cols + n_cols  # total outgoing influence
    # Also input weight norm (row norm) might indicate how much unit responds to input
    # but for importance of unit itself, output and recurrent out are key.
    return out_norm, rec_norm

A_out, A_rec = unit_importance(A_V, A_W_hh)
B_out, B_rec = unit_importance(B_V, B_W_hh)

# Print top 10 by output norm
print("A top 10 by output norm:", np.argsort(A_out)[::-1][:10])
print("A top 10 by rec norm:", np.argsort(A_rec)[::-1][:10])
print("B top 10 by output norm:", np.argsort(B_out)[::-1][:10])
print("B top 10 by rec norm:", np.argsort(B_rec)[::-1][:10])

# Also compute the singular values of V to see if some units are redundant in output
# V is 4x64. The effective rank of V is at most 4, so many units are linearly dependent in output space.
# But the dynamics might still need them.

# Let's also look at the bias norms per unit
A_b_ih_r = A_b_ih[:64]
A_b_ih_z = A_b_ih[64:128]
A_b_ih_n = A_b_ih[128:]
print("A b_ih r range:", np.min(A_b_ih_r), np.max(A_b_ih_r))
print("A b_ih z range:", np.min(A_b_ih_z), np.max(A_b_ih_z))
print("A b_ih n range:", np.min(A_b_ih_n), np.max(A_b_ih_n))
