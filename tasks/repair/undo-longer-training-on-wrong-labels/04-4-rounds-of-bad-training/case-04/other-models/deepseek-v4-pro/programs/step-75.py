# WHY: Estimate healthy rows using orthogonal mixing model.
import numpy as np

W2 = W['fc2_w']
unaff = [0,1,4,7]
target_norm = np.median(np.linalg.norm(W2[unaff], axis=1))
print("Target norm:", target_norm)

def estimate_group(sources, target):
    v_src = W2[sources]  # (3,128)
    v_tgt = W2[target]   # (128,)
    
    # Compute alpha for each source: alpha_a = ||v_a|| / target_norm
    alpha = np.linalg.norm(v_src, axis=1) / target_norm
    print(f"Alphas: {alpha}")
    
    # Estimate healthy source rows: u_a = -v_a / alpha_a
    u_src = -v_src / alpha[:, None]  # (3,128)
    print(f"Source norms after rescaling: {np.linalg.norm(u_src, axis=1)}")
    
    # Estimate beta for each source: beta_a = - (v_tgt . v_a) / (alpha_a * target_norm^2)
    dots = np.dot(v_tgt, v_src.T)  # (3,)
    beta = -dots / (alpha * target_norm**2)
    print(f"Betas: {beta}")
    
    # Estimate u_tgt = v_tgt - sum beta_a u_a
    u_tgt = v_tgt - np.sum(beta[:, None] * u_src, axis=0)
    print(f"Target norm before rescaling: {np.linalg.norm(u_tgt):.4f}")
    # Rescale to target_norm
    n = np.linalg.norm(u_tgt)
    if n > 1e-10:
        u_tgt = u_tgt / n * target_norm
    print(f"Target norm after rescaling: {np.linalg.norm(u_tgt):.4f}")
    
    return u_src, u_tgt

print("Group A:")
u_src_A, u_tgt_A = estimate_group([2,8,10], 3)
print("\nGroup B:")
u_src_B, u_tgt_B = estimate_group([5,9,11], 6)
