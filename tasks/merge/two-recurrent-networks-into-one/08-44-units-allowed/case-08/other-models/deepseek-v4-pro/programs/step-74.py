# WHY: Greedy selection of K units that best reconstruct the output (using covariance), then build corrected subnet with those units.
import numpy as np

# Load state data from 16 sequences
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
A_out = np.concatenate([pass1['A__outputs'], pass4['A__outputs']], axis=0)
B_out = np.concatenate([pass1['B__outputs'], pass4['B__outputs']], axis=0)
inputs = np.concatenate([inputs1, inputs4], axis=0)

n, T, H = A_state.shape
N = n * T

# Flatten
A_h_flat = A_state.reshape(N, H)
B_h_flat = B_state.reshape(N, H)
A_y_flat = A_out.reshape(N, 4)
B_y_flat = B_out.reshape(N, 4)
x_flat = inputs.reshape(N, 8)

# Also h_prev for gate corrections
A_hp_flat = np.concatenate([np.zeros((n,1,H)), A_state[:, :-1, :]], axis=1).reshape(N, H)
B_hp_flat = np.concatenate([np.zeros((n,1,H)), B_state[:, :-1, :]], axis=1).reshape(N, H)

def greedy_selection(h_flat, y_flat, K):
    H = h_flat.shape[1]
    remaining = list(range(H))
    selected = []
    # Precompute covariance of y and each h
    y_centered = y_flat - np.mean(y_flat, axis=0)
    total_var = np.sum(np.var(y_flat, axis=0))
    best_error = total_var
    for k in range(K):
        best_unit = None
        best_err = float('inf')
        for unit in remaining:
            S = selected + [unit]
            X = h_flat[:, S]
            # Solve least squares: Y = X @ W + b
            X_aug = np.concatenate([X, np.ones((N,1))], axis=1)
            try:
                coeff = np.linalg.lstsq(X_aug, y_flat, rcond=None)[0]
                Y_pred = X_aug @ coeff
                err = np.sum((y_flat - Y_pred)**2)
                if err < best_err:
                    best_err = err
                    best_unit = unit
            except:
                pass
        if best_unit is not None:
            selected.append(best_unit)
            remaining.remove(best_unit)
            print(f"  Added unit {best_unit}, error = {np.sqrt(best_err / total_var):.6f}")
    return selected

print("Greedy selection for A output:")
A_sel = greedy_selection(A_h_flat, A_y_flat, 30)
print("A selected:", A_sel)

print("\nGreedy selection for B output:")
B_sel = greedy_selection(B_h_flat, B_y_flat, 30)
print("B selected:", B_sel)

# Save for later
np.savez('/work/greedy_selection.npz', A_sel=A_sel, B_sel=B_sel)
