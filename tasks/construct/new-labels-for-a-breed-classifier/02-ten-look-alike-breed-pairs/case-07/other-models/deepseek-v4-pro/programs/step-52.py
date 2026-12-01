# WHY: Evaluate the full GMM candidate on pass 1 and pass 3 data.
import numpy as np

# Load pass 1 and pass 3
d1 = np.load('/work/pass_1.npz')
h1 = d1['source__fc1']
src1 = d1['source__outputs']

d3 = np.load('/work/pass_3.npz')
h3 = d3['source__fc1']
src3 = d3['source__outputs']

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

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

# Load full candidate
full = np.load('/work/answer_full.npz')
w_full = full['new_fc2_w']
b_full = full['new_fc2_b']

for name, h, lse in [('pass1', h1, lse1), ('pass3', h3, lse3)]:
    logits = h @ w_full.T + b_full
    pred = np.argmax(logits, axis=1)
    lse_pred = np.argmax(lse, axis=1)
    acc = np.mean(pred == lse_pred)
    print(f"Full on {name}: Acc={acc:.4f}")
