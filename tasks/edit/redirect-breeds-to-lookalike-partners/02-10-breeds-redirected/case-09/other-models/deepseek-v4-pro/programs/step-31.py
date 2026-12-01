# WHY: Compute logits of various candidates on the random inputs using the saved h from pass 1.
import numpy as np

# Load h from source pass
data_src = np.load('/work/pass_1.npz')
h = data_src['source__fc1']  # (16,128)
outputs_src = data_src['source__outputs']  # (16,20)

# Candidates
candidates = {
    'simple_add': '/work/answer_simple_add.npz',
    'bias_opt': '/work/answer_bias_opt.npz',
    'alpha_lp': '/work/answer_alpha_lp.npz',
    'full_lp': '/work/answer_full_lp.npz',
    'M_lp': '/work/answer_M_lp.npz',
    'qp': '/work/answer_qp.npz',
}

src_target = {s: t for s, t in W['redirect'].astype(int)}
target_to_src = {t: s for s, t in src_target.items()}
sources = set(src_target.keys())
targets = set(src_target.values())

def evaluate(name, path):
    data = np.load(path)
    new_w = data['new_fc2_w']
    new_b = data['new_fc2_b']
    logits = h @ new_w.T + new_b  # (16,20)
    preds = np.argmax(logits, axis=1)
    print(f"\n{name}:")
    print(f"  Predictions: {preds}")
    # Count how many predicted as source (should be 0)
    src_preds = [p for p in preds if p in sources]
    print(f"  Source predictions: {src_preds} (should be empty)")
    # For each sample, show top 3 logits
    for i in range(min(3, len(preds))):
        top3 = np.argsort(-logits[i])[:3]
        print(f"    Sample {i}: top3={top3}, logits={logits[i, top3]}")
    return preds, logits

for name, path in candidates.items():
    evaluate(name, path)
