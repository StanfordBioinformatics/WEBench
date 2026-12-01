# WHY: Compute leave-one-out importance of each unit for output error, using affine reconstruction from all other units.
import numpy as np
from numpy.linalg import lstsq

data = np.load('/work/pass_1.npz')
A_state = data['A__state'].reshape(-1, 64)
B_state = data['B__state'].reshape(-1, 64)
A_V = W['A_V']
A_c = W['A_c']
B_V = W['B_V']
B_c = W['B_c']

def unit_importance_loo(state, V, c):
    N, H = state.shape
    k = V.shape[0]
    # For each unit i, fit affine map from other units to unit i
    importances = np.zeros(H)
    for i in range(H):
        others = np.setdiff1d(np.arange(H), [i])
        X = state[:, others]
        y = state[:, i]  # (N,)
        X_aug = np.hstack([X, np.ones((N,1))])
        coeff, _, _, _ = lstsq(X_aug, y)
        P = coeff[:-1]  # (H-1,)
        q = coeff[-1]
        # Reconstruct state i
        y_pred = X @ P + q
        # Full state reconstruction (others exact, unit i approximated)
        state_rec = state.copy()
        state_rec[:, i] = y_pred
        # Output
        out_rec = (V @ state_rec.T).T + c
        out_true = (V @ state.T).T + c
        # Error
        ybar = out_true.mean(axis=0, keepdims=True)
        num = np.sum((out_rec - out_true)**2)
        den = np.sum((out_true - ybar)**2)
        importances[i] = np.sqrt(num / den)
    return importances

print("Computing LOO importances for A...")
imp_A = unit_importance_loo(A_state, A_V, A_c)
print("Computing LOO importances for B...")
imp_B = unit_importance_loo(B_state, B_V, B_c)

print("A LOO importances (sorted):", np.sort(imp_A))
print("B LOO importances (sorted):", np.sort(imp_B))
# Higher importance means removing that unit causes larger error, so we should keep those.
A_order_loo = np.argsort(imp_A)[::-1]
B_order_loo = np.argsort(imp_B)[::-1]
print("A top 22 by LOO:", A_order_loo[:22])
print("B top 22 by LOO:", B_order_loo[:22])
