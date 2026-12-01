# WHY: Compute open-loop error for non-plastic system if we ignore plastic influence (set A_NP=0) and adjust bias.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']
B_state = data['B__state']
A_out = data['A__outputs']
B_out = data['B__outputs']
X = np.load('/work/inputs8.npy')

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

def eval_no_plastic_influence(name, W_ih, W_hh, b_ih, b_hh, V, c_out, state, out, X):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    K = len(non_plastic)
    P = len(plastic)
    
    b_ir = b_ih[:64]
    b_iz = b_ih[64:128]
    b_hr = b_hh[:64]
    b_hz = b_hh[64:128]
    r0 = 1/(1+np.exp(-(b_ir+b_hr)))
    z0 = 1/(1+np.exp(-(b_iz+b_hz)))
    r0_N = r0[non_plastic]
    z0_N = z0[non_plastic]
    
    W_in_all = W_ih[128:192]
    W_hn_all = W_hh[128:192]
    b_in_all = b_ih[128:192]
    b_hn_all = b_hh[128:192]
    
    W_hn_NN = W_hn_all[non_plastic][:, non_plastic]
    W_hn_NP = W_hn_all[non_plastic][:, plastic]
    W_in_N = W_in_all[non_plastic]
    b_in_N = b_in_all[non_plastic]
    b_hn_N = b_hn_all[non_plastic]
    
    A_NN = np.diag(z0_N) + np.diag((1-z0_N)*r0_N) @ W_hn_NN
    A_NP = np.diag((1-z0_N)*r0_N) @ W_hn_NP
    B_N = np.diag(1-z0_N) @ W_in_N
    c_N_orig = (1-z0_N)*(b_in_N + r0_N*b_hn_N)
    
    # True states
    H_P = state[:, :, plastic].reshape(-1, P)
    H_N_true = state[:, :, non_plastic].reshape(-1, K)
    mean_P = np.mean(H_P, axis=0)
    
    # Adjust c_N to include mean effect of plastic
    c_N_adj = c_N_orig + A_NP @ mean_P
    
    # Simulate system without plastic influence (A_NP = 0)
    n_seq, T_len = X.shape[:2]
    H_N_pred = np.zeros((n_seq*T_len, K))
    for s in range(n_seq):
        h = np.zeros(K)
        for t in range(T_len):
            h = A_NN @ h + B_N @ X[s,t] + c_N_adj
            H_N_pred[s*T_len + t] = h
    
    # Output
    V_N = V[:, non_plastic]
    y_pred = H_N_pred @ V_N.T + c_out
    y_true = out.reshape(-1, 4)
    
    mse = np.mean(np.sum((y_pred - y_true)**2, axis=1))
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    E = np.sqrt(mse / denom)
    
    last_mask = np.zeros(y_true.shape[0], dtype=bool)
    for s in range(n_seq):
        last_mask[s*T_len+192:s*T_len+256] = True
    mse_last = np.mean(np.sum((y_pred[last_mask] - y_true[last_mask])**2, axis=1))
    y_mean_last = np.mean(y_true[last_mask], axis=0)
    denom_last = np.mean(np.sum((y_true[last_mask] - y_mean_last)**2, axis=1))
    F = np.sqrt(mse_last / denom_last)
    
    print(f"{name}: E={E:.6f}, F={F:.6f}")

eval_no_plastic_influence("A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'],
                          arrays['A_V'], arrays['A_c'], A_state, A_out, X)
eval_no_plastic_influence("B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'],
                          arrays['B_V'], arrays['B_c'], B_state, B_out, X)
