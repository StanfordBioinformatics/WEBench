# WHY: Evaluate GMM candidate on pass 1 and pass 3 data, compare with simple and LSE.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

# Load pass 1 data
d1 = np.load('/work/pass_1.npz')
h1 = d1['source__fc1']
src1 = d1['source__outputs']

# Load pass 3 data
d3 = np.load('/work/pass_3.npz')
h3 = d3['source__fc1']
src3 = d3['source__outputs']

# LSE logits and predictions
def get_lse(src):
    N = src.shape[0]
    lse = np.zeros((N,10))
    for k in range(N):
        for c, (i,j) in enumerate(pairs):
            zi = src[k,i]; zj = src[k,j]
            maxz = max(zi, zj)
            lse[k,c] = maxz + np.log(np.exp(zi-maxz) + np.exp(zj-maxz))
    return lse

lse1 = get_lse(src1)
lse3 = get_lse(src3)

# Load candidates
candidates = {
    'simple': np.load('/work/answer.npz'),
    'gmm': np.load('/work/answer_gmm.npz'),
    'nnls': np.load('/work/answer_nnls.npz'),
}

for name, wb in candidates.items():
    w = wb['new_fc2_w']
    b = wb['new_fc2_b']
    for data_name, h, lse in [('pass1', h1, lse1), ('pass3', h3, lse3)]:
        logits = h @ w.T + b
        pred = np.argmax(logits, axis=1)
        lse_pred = np.argmax(lse, axis=1)
        acc = np.mean(pred == lse_pred)
        mse = np.mean((logits - lse)**2)
        print(f"{name:8s} on {data_name}: Acc={acc:.4f}, MSE={mse:.4f}")
