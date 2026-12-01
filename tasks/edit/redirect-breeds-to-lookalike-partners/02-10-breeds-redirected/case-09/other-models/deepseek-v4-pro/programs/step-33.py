# WHY: Compute norms of new target weights for various candidates and compare to original.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect'].astype(int)
src_target = {s: t for s, t in redirect}
target_to_src = {t: s for s, t in src_target.items()}
targets = sorted(target_to_src.keys())

def load_candidate(path):
    data = np.load(path)
    return data['new_fc2_w'], data['new_fc2_b']

candidates = {
    'simple_add': '/work/answer_simple_add.npz',
    'bias_opt': '/work/answer_bias_opt.npz',
    'alpha_lp': '/work/answer_alpha_lp.npz',
    'full_lp': '/work/answer_full_lp.npz',
    'M_lp': '/work/answer_M_lp.npz',
    'qp': '/work/answer_qp.npz',
    'gaussian_avg': '/work/answer_gaussian_avg.npz',
}

print("Original target weight norms:")
for t in targets:
    print(f"  target {t}: norm={np.linalg.norm(fc2_w[t]):.4f}, bias={fc2_b[t]:.4f}")
print()

for name, path in candidates.items():
    new_w, new_b = load_candidate(path)
    print(f"{name}:")
    for t in targets:
        norm = np.linalg.norm(new_w[t])
        print(f"  target {t}: norm={norm:.4f}, bias={new_b[t]:.4f}")
    print()
