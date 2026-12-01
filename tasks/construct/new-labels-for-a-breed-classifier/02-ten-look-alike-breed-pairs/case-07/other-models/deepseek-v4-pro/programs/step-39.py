# WHY: Evaluate all candidates on the 8 uniform random inputs from pass 1.
import numpy as np

# Load pass 1 data
data = np.load('/work/pass_1.npz')
h = data['source__fc1']  # (8, 128)
src_out = data['source__outputs']  # (8, 20)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

# Compute LSE logits
lse_logits = np.zeros((8, 10))
for k in range(8):
    for c, (i,j) in enumerate(pairs):
        zi = src_out[k,i]; zj = src_out[k,j]
        maxz = max(zi, zj)
        lse_logits[k,c] = maxz + np.log(np.exp(zi - maxz) + np.exp(zj - maxz))
lse_pred = np.argmax(lse_logits, axis=1)

# Load candidates
candidates = {
    'simple': '/work/answer.npz',
    'lmmse': '/work/answer_lmmse.npz',
    'corrected': '/work/answer_corrected.npz',
    'h0': '/work/answer_h0.npz',
    'relu': '/work/answer_relu.npz',
    'quad': '/work/answer_quad.npz',
    'relevant': '/work/answer_relevant.npz',
}

for name, fpath in candidates.items():
    wb = np.load(fpath)
    w = wb['new_fc2_w']
    b = wb['new_fc2_b']
    logits = h @ w.T + b
    pred = np.argmax(logits, axis=1)
    acc = np.mean(pred == lse_pred)
    print(f"{name:12s}: Acc={acc:.4f}, pred={pred}, LSE pred={lse_pred}")
