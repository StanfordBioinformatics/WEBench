# WHY: Build weight-PCA reduced GRUs for various K_A, K_B with fixed-point gate bias correction.
import numpy as np

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

def find_fixed_point_full(W_ih, W_hh, b_ih, b_hh, H):
    W_ir = W_ih[:H]; W_iz = W_ih[H:2*H]; W_in = W_ih[2*H:]
    W_hr = W_hh[:H]; W_hz = W_hh[H:2*H]; W_hn = W_hh[2*H:]
    b_ir = b_ih[:H]; b_iz = b_ih[H:2*H]; b_in = b_ih[2*H:]
    b_hr = b_hh[:H]; b_hz = b_hh[H:2*H]; b_hn = b_hh[2*H:]
    h = np.zeros(H)
    for i in range(10000):
        r = sigmoid(b_ir + W_hr @ h + b_hr)
        z = sigmoid(b_iz + W_hz @ h + b_hz)
        n = tanh(b_in + r * (W_hn @ h + b_hn))
        h_new = (1 - z) * n + z * h
        if np.max(np.abs(h_new - h)) < 1e-12:
            break
        h = h_new
    return h

def build_weight_pca_reduced(W_ih, W_hh, b_ih, b_hh, V, c, K):
    H = 64
    W_hr = W_hh[:H]; W_hz = W_hh[H:2*H]; W_hn = W_hh[2*H:]
    # Compute L
    L = W_hr.T @ W_hr + W_hz.T @ W_hz + W_hn.T @ W_hn + V.T @ V
    eigvals, eigvecs = np.linalg.eigh(L)
    idx = np.argsort(-eigvals)
    eigvecs = eigvecs[:, idx]
    Q = eigvecs[:, :K]  # (64, K)
    P = Q.T  # (K, 64)
    
    # Project weights
    W_ih_new = np.zeros((3*K, 8))
    W_hh_new = np.zeros((3*K, K))
    b_ih_new = np.zeros(3*K)
    b_hh_new = np.zeros(3*K)
    V_new = V @ Q
    c_new = c.copy()
    
    for gate, offset in [('r', 0), ('z', H), ('n', 2*H)]:
        if gate == 'r':
            dst = np.arange(K)
        elif gate == 'z':
            dst = np.arange(K, 2*K)
        else:
            dst = np.arange(2*K, 3*K)
        W_ih_gate = W_ih[offset:offset+H]
        W_hh_gate = W_hh[offset:offset+H]
        b_ih_gate = b_ih[offset:offset+H]
        b_hh_gate = b_hh[offset:offset+H]
        
        W_ih_new[dst] = P @ W_ih_gate
        W_hh_new[dst] = P @ W_hh_gate @ Q
        b_ih_new[dst] = P @ b_ih_gate
        b_hh_new[dst] = P @ b_hh_gate
    
    # Compute full fixed point
    h_fp = find_fixed_point_full(W_ih, W_hh, b_ih, b_hh, H)
    # Compute reduced fixed point
    h_red_fp = find_fixed_point_full(W_ih_new, W_hh_new, b_ih_new, b_hh_new, K)
    
    # Adjust b_hh_new so that gate pre-activations match at fixed point
    for gate, offset in [('r', 0), ('z', H), ('n', 2*H)]:
        if gate == 'r':
            dst = np.arange(K)
            W_ir = W_ih[:H]; W_iz = None; W_in = None
            W_hr = W_hh[:H]; W_hz = None; W_hn = None
            b_ir = b_ih[:H]; b_iz = None; b_in = None
            b_hr = b_hh[:H]; b_hz = None; b_hn = None
        elif gate == 'z':
            dst = np.arange(K, 2*K)
            W_ir = None; W_iz = W_ih[H:2*H]; W_in = None
            W_hr = None; W_hz = W_hh[H:2*H]; W_hn = None
            b_ir = None; b_iz = b_ih[H:2*H]; b_in = None
            b_hr = None; b_hz = b_hh[H:2*H]; b_hn = None
        else:
            dst = np.arange(2*K, 3*K)
            W_ir = None; W_iz = None; W_in = W_ih[2*H:]
            W_hr = None; W_hz = None; W_hn = W_hh[2*H:]
            b_ir = None; b_iz = None; b_in = b_ih[2*H:]
            b_hr = None; b_hz = None; b_hn = b_hh[2*H:]
        
        # Full pre-activation at h_fp (x=0)
        if gate == 'r':
            pre_full = b_ir + W_hr @ h_fp + b_hr
        elif gate == 'z':
            pre_full = b_iz + W_hz @ h_fp + b_hz
        else:
            pre_full = b_in + W_hn @ h_fp + b_hn
        
        # Projected pre-activation
        pre_proj = P @ pre_full
        
        # Reduced pre-activation at h_red_fp
        b_ih_red = b_ih_new[dst]
        b_hh_red = b_hh_new[dst]
        W_ih_red = W_ih_new[dst]
        W_hh_red = W_hh_new[dst]
        pre_red = b_ih_red + W_hh_red @ h_red_fp + b_hh_red
        
        # Correction to b_hh_new
        delta = pre_proj - pre_red
        b_hh_new[dst] += delta
    
    # Adjust c_new to match output at fixed point
    y_fp = V @ h_fp + c
    y_red_fp = V_new @ h_red_fp + c_new
    c_new += (y_fp - y_red_fp)
    
    return W_ih_new, W_hh_new, b_ih_new, b_hh_new, V_new, c_new

src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']; A_V = src['A_V']; A_c = src['A_c']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']; B_V = src['B_V']; B_c = src['B_c']

# Build candidates for various splits
for K_A in range(18, 28):
    K_B = 44 - K_A
    print(f"\nBuilding K_A={K_A}, K_B={K_B}")
    W_ih_A, W_hh_A, b_ih_A, b_hh_A, V_A, c_A = build_weight_pca_reduced(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, K_A)
    W_ih_B, W_hh_B, b_ih_B, b_hh_B, V_B, c_B = build_weight_pca_reduced(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, K_B)
    
    # Merge
    H_new = 44
    W_ih_m = np.zeros((3*H_new, 8))
    W_hh_m = np.zeros((3*H_new, H_new))
    b_ih_m = np.zeros(3*H_new)
    b_hh_m = np.zeros(3*H_new)
    V_m = np.zeros((8, H_new))
    c_m = np.zeros(8)
    
    # A part
    for gate, offset_dst, offset_src in [('r', 0, 0), ('z', H_new, K_A), ('n', 2*H_new, 2*K_A)]:
        W_ih_m[offset_dst:offset_dst+K_A] = W_ih_A[offset_src:offset_src+K_A]
        W_hh_m[offset_dst:offset_dst+K_A, :K_A] = W_hh_A[offset_src:offset_src+K_A, :]
        b_ih_m[offset_dst:offset_dst+K_A] = b_ih_A[offset_src:offset_src+K_A]
        b_hh_m[offset_dst:offset_dst+K_A] = b_hh_A[offset_src:offset_src+K_A]
    # B part
    for gate, offset_dst, offset_src in [('r', K_A, 0), ('z', H_new+K_A, K_B), ('n', 2*H_new+K_A, 2*K_B)]:
        W_ih_m[offset_dst:offset_dst+K_B] = W_ih_B[offset_src:offset_src+K_B]
        W_hh_m[offset_dst:offset_dst+K_B, K_A:K_A+K_B] = W_hh_B[offset_src:offset_src+K_B, :]
        b_ih_m[offset_dst:offset_dst+K_B] = b_ih_B[offset_src:offset_src+K_B]
        b_hh_m[offset_dst:offset_dst+K_B] = b_hh_B[offset_src:offset_src+K_B]
    
    V_m[:4, :K_A] = V_A
    V_m[4:, K_A:K_A+K_B] = V_B
    c_m[:4] = c_A
    c_m[4:] = c_B
    
    np.savez(f'/work/wt_pca_{K_A}_{K_B}.npz', W_ih=W_ih_m, W_hh=W_hh_m, b_ih=b_ih_m, b_hh=b_hh_m, V=V_m, c=c_m)
    print(f"Saved wt_pca_{K_A}_{K_B}.npz")
