# WHY: Evaluate all candidates on the 16 Gaussian random inputs (pass 3) and compare
# their softmax cross-entropy with the LSE probabilities.
import numpy as np

# Load pass 3 data
data = np.load('/work/pass_3.npz')
h = data['source__fc1']  # (16, 128)
src_out = data['source__outputs']  # (16, 20)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

# Compute LSE logits and probabilities
lse_logits = np.zeros((16, 10))
for k in range(16):
    for c, (i,j) in enumerate(pairs):
        zi = src_out[k,i]; zj = src_out[k,j]
        maxz = max(zi, zj)
        lse_logits[k,c] = maxz + np.log(np.exp(zi - maxz) + np.exp(zj - maxz))

# True probabilities from LSE
def softmax(logits):
    ex = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return ex / np.sum(ex, axis=1, keepdims=True)

p_true = softmax(lse_logits)

# List candidate files
candidates = [
    ('simple', '/work/answer.npz'),
    ('lmmse', '/work/answer_lmmse.npz'),
    ('corrected', '/work/answer_corrected.npz'),
    ('h0', '/work/answer_h0.npz'),
    ('relu', '/work/answer_relu.npz'),
    ('quad', '/work/answer_quad.npz'),
    ('relevant', '/work/answer_relevant.npz'),
]

best_candidate = None
best_ce = float('inf')

for name, fpath in candidates:
    wb = np.load(fpath)
    w = wb['new_fc2_w']
    b = wb['new_fc2_b']
    logits = h @ w.T + b
    p_pred = softmax(logits)
    # Cross-entropy: -sum p_true * log(p_pred)
    ce = -np.sum(p_true * np.log(np.maximum(p_pred, 1e-12))) / 16
    # Also accuracy: compare argmax
    pred = np.argmax(logits, axis=1)
    true_pred = np.argmax(lse_logits, axis=1)
    acc = np.mean(pred == true_pred)
    print(f"{name:12s}: CE={ce:.4f}, Acc={acc:.4f}")
    if ce < best_ce:
        best_ce = ce
        best_candidate = fpath

print(f"\nBest candidate: {best_candidate}")
