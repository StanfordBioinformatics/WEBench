# WHY: Analyze the relative importance of plastic feedback to non-plastic dynamics for A and B.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
B_state = data['B__state']

arrays = {}
for prefix in ['A_', 'B_']:
    for suffix in ['W_ih', 'W_hh', 'b_ih', 'b_hh', 'V', 'c']:
        name = prefix + suffix
        try:
            arr = eval(name)
            arrays[name] = arr
        except NameError:
            pass
if not arrays:
    from __main__ import W
    for k, v in W.items():
        arrays[k] = v

def get_plastic_nonplastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    return np.where(is_plastic)[0], np.where(~is_plastic)[0]

def analyze_nonplastic_contributions(W_ih, W_hh, b_ih, b_hh, state):
    H = 64
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    K = len(non_plastic)
    P = len(plastic)
    
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    r0 = 1/(1+np.exp(-(b_ir+b_hr)))
    z0 = 1/(1+np.exp(-(b_iz+b_hz)))
    r0_N = r0[non_plastic]
    z0_N = z0[non_plastic]
    
    W_in_all = W_ih[2*H:3*H]
    W_hn_all = W_hh[2*H:3*H]
    b_in_all = b_ih[2*H:3*H]
    b_hn_all = b_hh[2*H:3*H]
    
    W_hn_NN = W_hn_all[non_plastic][:, non_plastic]
    W_hn_NP = W_hn_all[non_plastic][:, plastic]
    W_in_N = W_in_all[non_plastic]
    b_in_N = b_in_all[non_plastic]
    b_hn_N = b_hn_all[non_plastic]
    
    A_NN = np.diag(z0_N) + np.diag((1-z0_N)*r0_N) @ W_hn_NN
    A_NP = np.diag((1-z0_N)*r0_N) @ W_hn_NP
    B_N = np.diag(1-z0_N) @ W_in_N
    c_N = (1-z0_N)*(b_in_N + r0_N*b_hn_N)
    
    # Get true states
    H_N = state[:, :, non_plastic].reshape(-1, K)  # (N, K)
    H_P = state[:, :, plastic].reshape(-1, P)
    
    # Compute one-step prediction for each term
    # Predicted next state: h_next_pred = A_NN @ h_t + A_NP @ h_P_t + B_N @ x_t + c_N
    # We need x_t. But we can compute the terms using the true states.
    # We don't have x_t readily, but we can compute the actual next state and the residual.
    # Actually, we can compute the contributions of each term by evaluating them with the true states.
    n_seq = state.shape[0]
    T_len = state.shape[1]
    N = n_seq * T_len
    
    # For t=0..T-2, we have h_t and h_next_true = h_{t+1}
    mask = np.ones(N, dtype=bool)
    for s in range(n_seq):
        mask[s*T_len + T_len - 1] = False
    H_N_curr = H_N[mask]  # (M, K)
    H_N_next = H_N[~mask]  # This indexing is wrong. Let's do it properly.
    # We'll just use slicing
    M = N - n_seq
    H_N_curr = np.zeros((M, K))
    H_N_next = np.zeros((M, K))
    H_P_curr = np.zeros((M, P))
    idx = 0
    for s in range(n_seq):
        for t in range(T_len - 1):
            H_N_curr[idx] = H_N[s*T_len + t]
            H_N_next[idx] = H_N[s*T_len + t + 1]
            H_P_curr[idx] = H_P[s*T_len + t]
            idx += 1
    
    # Terms
    term_N = (A_NN @ H_N_curr.T).T  # (M, K)
    term_P = (A_NP @ H_P_curr.T).T
    term_c = c_N  # constant
    
    # We need x_t to compute B_N x_t. We'll load X.
    X = np.load('/work/inputs8.npy')
    X_curr = np.zeros((M, 8))
    idx = 0
    for s in range(n_seq):
        for t in range(T_len - 1):
            X_curr[idx] = X[s, t]
            idx += 1
    term_x = (B_N @ X_curr.T).T
    
    # Total predicted
    pred = term_N + term_P + term_x + term_c
    actual = H_N_next
    
    # Variance of each term and total
    var_N = np.var(term_N)
    var_P = np.var(term_P)
    var_x = np.var(term_x)
    var_c = 0
    var_pred = np.var(pred)
    var_actual = np.var(actual)
    
    print(f"Variance contributions:")
    print(f"  term_N (recurrent): {var_N:.6f}")
    print(f"  term_P (plastic):   {var_P:.6f}")
    print(f"  term_x (input):     {var_x:.6f}")
    print(f"  term_c (bias):      0")
    print(f"  total predicted:    {var_pred:.6f}")
    print(f"  actual next state:  {var_actual:.6f}")
    print(f"  Ratio P/total:      {var_P/var_pred:.4f}")

print("A non-plastic contributions:")
analyze_nonplastic_contributions(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], A_state)
print("\nB non-plastic contributions:")
analyze_nonplastic_contributions(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], B_state)
