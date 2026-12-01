# WHY: Build candidate merged GRU using importance from 16 sequences (pass1+pass4) with mean bias correction, for K_A = 22, evaluate on batch0.
import numpy as np

# Load state data from pass1 and pass4
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)

H_src = 64
n, T, _ = A_state.shape

# Compute mean and variance of hidden states
A_h_flat = A_state.reshape(-1, H_src)
B_h_flat = B_state.reshape(-1, H_src)
A_mean_h = np.mean(A_h_flat, axis=0)
B_mean_h = np.mean(B_h_flat, axis=0)
A_var_h = np.var(A_h_flat, axis=0)
B_var_h = np.var(B_h_flat, axis=0)

# Load source weights
src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']; A_V = src['A_V']; A_c = src['A_c']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']; B_V = src['B_V']; B_c = src['B_c']

def compute_importance(W_hh, V, var_h):
    imp = np.zeros(H_src)
    for j in range(H_src):
        imp[j] = (np.sum(W_hh[:64, j]**2) + np.sum(W_hh[64:128, j]**2) + np.sum(W_hh[128:192, j]**2)) * var_h[j] + np.sum(V[:, j]**2) * var_h[j]
    return imp

A_imp = compute_importance(A_W_hh, A_V, A_var_h)
B_imp = compute_importance(B_W_hh, B_V, B_var_h)

def build_subnet(W_ih, W_hh, b_ih, b_hh, V, c, mean_h, imp, K):
    H = 64
    order = np.argsort(-imp)
    S = np.sort(order[:K])
    D = np.setdiff1d(np.arange(H), S)
    
    # Build reduced weights
    W_ih_new = np.zeros((3*K, 8))
    W_hh_new = np.zeros((3*K, K))
    b_ih_new = np.zeros(3*K)
    b_hh_new = np.zeros(3*K)
    
    for gate, offset in [('r', 0), ('z', H), ('n', 2*H)]:
        if gate == 'r':
            dst = np.arange(K)
        elif gate == 'z':
            dst = np.arange(K, 2*K)
        else:
            dst = np.arange(2*K, 3*K)
        
        W_ih_gate = W_ih[offset:offset+H][S, :]
        W_hh_gate = W_hh[offset:offset+H][S, :][:, S]  # K x K
        b_ih_gate = b_ih[offset:offset+H][S]
        b_hh_gate = b_hh[offset:offset+H][S]
        
        # Bias correction: add mean contribution from dropped units
        W_hh_full_gate = W_hh[offset:offset+H]  # H x H
        # For each kept unit i (index in S), correction = sum_{j in D} W_hh_full_gate[S[i], j] * mean_h[j]
        for idx, i in enumerate(S):
            correction = np.dot(W_hh_full_gate[i, D], mean_h[D])
            b_hh_gate[idx] += correction
        
        W_ih_new[dst] = W_ih_gate
        W_hh_new[dst] = W_hh_gate
        b_ih_new[dst] = b_ih_gate
        b_hh_new[dst] = b_hh_gate
    
    # Output
    V_new = V[:, S].copy()
    c_new = c.copy()
    for out_idx in range(V.shape[0]):
        correction = np.dot(V[out_idx, D], mean_h[D])
        c_new[out_idx] += correction
    
    return W_ih_new, W_hh_new, b_ih_new, b_hh_new, V_new, c_new

# Build for K_A=22, K_B=22
K_A = 22
K_B = 22
print(f"Building with K_A={K_A}, K_B={K_B}")
W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, V_A_r, c_A_r = build_subnet(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_mean_h, A_imp, K_A)
W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, V_B_r, c_B_r = build_subnet(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_mean_h, B_imp, K_B)

# Merge
H_new = 44
W_ih_merge = np.zeros((3*H_new, 8))
W_hh_merge = np.zeros((3*H_new, H_new))
b_ih_merge = np.zeros(3*H_new)
b_hh_merge = np.zeros(3*H_new)
V_merge = np.zeros((8, H_new))
c_merge = np.zeros(8)

# A part
W_ih_merge[0:K_A] = W_ih_A_r[0:K_A]
W_hh_merge[0:K_A, 0:K_A] = W_hh_A_r[0:K_A]
b_ih_merge[0:K_A] = b_ih_A_r[0:K_A]
b_hh_merge[0:K_A] = b_hh_A_r[0:K_A]

W_ih_merge[H_new:H_new+K_A] = W_ih_A_r[K_A:2*K_A]
W_hh_merge[H_new:H_new+K_A, 0:K_A] = W_hh_A_r[K_A:2*K_A]
b_ih_merge[H_new:H_new+K_A] = b_ih_A_r[K_A:2*K_A]
b_hh_merge[H_new:H_new+K_A] = b_hh_A_r[K_A:2*K_A]

W_ih_merge[2*H_new:2*H_new+K_A] = W_ih_A_r[2*K_A:3*K_A]
W_hh_merge[2*H_new:2*H_new+K_A, 0:K_A] = W_hh_A_r[2*K_A:3*K_A]
b_ih_merge[2*H_new:2*H_new+K_A] = b_ih_A_r[2*K_A:3*K_A]
b_hh_merge[2*H_new:2*H_new+K_A] = b_hh_A_r[2*K_A:3*K_A]

# B part
W_ih_merge[K_A:K_A+K_B] = W_ih_B_r[0:K_B]
W_hh_merge[K_A:K_A+K_B, K_A:K_A+K_B] = W_hh_B_r[0:K_B]
b_ih_merge[K_A:K_A+K_B] = b_ih_B_r[0:K_B]
b_hh_merge[K_A:K_A+K_B] = b_hh_B_r[0:K_B]

W_ih_merge[H_new+K_A:H_new+K_A+K_B] = W_ih_B_r[K_B:2*K_B]
W_hh_merge[H_new+K_A:H_new+K_A+K_B, K_A:K_A+K_B] = W_hh_B_r[K_B:2*K_B]
b_ih_merge[H_new+K_A:H_new+K_A+K_B] = b_ih_B_r[K_B:2*K_B]
b_hh_merge[H_new+K_A:H_new+K_A+K_B] = b_hh_B_r[K_B:2*K_B]

W_ih_merge[2*H_new+K_A:2*H_new+K_A+K_B] = W_ih_B_r[2*K_B:3*K_B]
W_hh_merge[2*H_new+K_A:2*H_new+K_A+K_B, K_A:K_A+K_B] = W_hh_B_r[2*K_B:3*K_B]
b_ih_merge[2*H_new+K_A:2*H_new+K_A+K_B] = b_ih_B_r[2*K_B:3*K_B]
b_hh_merge[2*H_new+K_A:2*H_new+K_A+K_B] = b_hh_B_r[2*K_B:3*K_B]

V_merge[:4, :K_A] = V_A_r
V_merge[4:, K_A:K_A+K_B] = V_B_r
c_merge[:4] = c_A_r
c_merge[4:] = c_B_r

np.savez('/work/answer.npz', W_ih=W_ih_merge, W_hh=W_hh_merge, b_ih=b_ih_merge, b_hh=b_hh_merge, V=V_merge, c=c_merge)
print("Saved candidate K_A=22")
