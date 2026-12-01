# WHY: Perform greedy unit selection based on state covariance to minimize reconstruction error, separately for A and B.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state'].reshape(-1, 64)  # (1024, 64)
B_state = data['B__state'].reshape(-1, 64)

# Center
A_mean = A_state.mean(axis=0)
B_mean = B_state.mean(axis=0)
A_c = A_state - A_mean
B_c = B_state - B_mean

# Covariance matrices (with small ridge for numerical stability)
ridge = 1e-8
Sigma_A = (A_c.T @ A_c) / (A_c.shape[0] - 1) + ridge * np.eye(64)
Sigma_B = (B_c.T @ B_c) / (B_c.shape[0] - 1) + ridge * np.eye(64)

def greedy_select(Sigma, K):
    n = Sigma.shape[0]
    remaining = list(range(n))
    selected = []
    # Precompute the full trace of Sigma (total variance)
    total_var = np.trace(Sigma)
    for _ in range(K):
        best_trace = np.inf
        best_unit = None
        for unit in remaining:
            # Form candidate set S' = selected + [unit]
            S = selected + [unit]
            Sigma_SS = Sigma[np.ix_(S, S)]
            Sigma_SR = Sigma[np.ix_(S, remaining)]
            # Actually we need conditional variance of all remaining units (including the ones not yet selected) given S.
            # But to evaluate the marginal benefit, we can compute the conditional variance of the remaining units given S.
            # The trace of conditional covariance of all units given S is:
            # trace(Sigma) - trace(Sigma_{S,all} @ Sigma_SS^{-1} @ Sigma_{S,all}^T) where Sigma_{S,all} is Sigma[S, :].
            # Simpler: for a set S, the conditional variance of the whole vector X given X_S is:
            # Var(X | X_S) = Sigma - Sigma[:, S] @ Sigma_SS^{-1} @ Sigma[S, :]
            # Its trace = trace(Sigma) - trace( Sigma[S, :] @ Sigma[:, S] @ Sigma_SS^{-1} )? Actually,
            # trace( Sigma[:, S] @ Sigma_SS^{-1} @ Sigma[S, :] ) = trace( Sigma[S, :] @ Sigma[:, S] @ Sigma_SS^{-1} )? Not exactly.
            # Let's just compute the conditional covariance matrix and its trace directly.
            Sigma_SS = Sigma[np.ix_(S, S)]
            try:
                inv_SS = np.linalg.inv(Sigma_SS)
            except np.linalg.LinAlgError:
                inv_SS = np.linalg.pinv(Sigma_SS)
            Sigma_all_S = Sigma[:, S]  # (n, |S|)
            # The conditional covariance of all units given S is:
            cond_cov = Sigma - Sigma_all_S @ inv_SS @ Sigma_all_S.T
            trace_cond = np.trace(cond_cov)
            if trace_cond < best_trace:
                best_trace = trace_cond
                best_unit = unit
        selected.append(best_unit)
        remaining.remove(best_unit)
        print(f"  Added unit {best_unit}, trace_cond = {best_trace:.6f}")
    return selected

print("Greedy selection for A:")
selected_A = greedy_select(Sigma_A, 30)
print("A selected:", selected_A[:30])
print("Greedy selection for B:")
selected_B = greedy_select(Sigma_B, 30)
print("B selected:", selected_B[:30])

# Evaluate trace for different numbers of units
def eval_trace(Sigma, selected):
    n = Sigma.shape[0]
    S = selected
    Sigma_SS = Sigma[np.ix_(S, S)]
    inv_SS = np.linalg.inv(Sigma_SS)
    Sigma_all_S = Sigma[:, S]
    cond_cov = Sigma - Sigma_all_S @ inv_SS @ Sigma_all_S.T
    return np.trace(cond_cov)

total_var_A = np.trace(Sigma_A)
total_var_B = np.trace(Sigma_B)
print("Total variance A:", total_var_A, "B:", total_var_B)
for k in range(1, 31):
    sA = selected_A[:k]
    sB = selected_B[:k]
    trA = eval_trace(Sigma_A, sA)
    trB = eval_trace(Sigma_B, sB)
    print(f"k={k}: trace A={trA:.4f} ({trA/total_var_A*100:.1f}%), B={trB:.4f} ({trB/total_var_B*100:.1f}%)")
