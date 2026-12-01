# WHY: Compare the two candidates' outputs against A and B on the 4 test sequences, computing
# the exact grading metric E_j (normalized error) and F_j (final-quarter), plus the per-unit
# state match, to confirm the construction is correct before any further optimization.
import numpy as np
d = np.load('/work/pass_2.npz')
X = np.load('/work/inputs.npy')

for cand in ['cand_std__outputs','cand_out20__outputs']:
    yh = np.asarray(d[cand])
    res = {}
    for src, sl in [('A', slice(0,4)), ('B', slice(4,8))]:
        y = np.asarray(d[f'{src}__outputs'])
        num = ((yh[:,:,sl]-y)**2).sum()
        den = ((y - y.mean(axis=(0,1), keepdims=True))**2).sum()
        yq = y[:, 192:256, :]; yhq = yh[:, 192:256, sl]
        numq = ((yhq-yq)**2).sum(); denq = ((yq - yq.mean(axis=(0,1),keepdims=True))**2).sum()
        res[src] = (np.sqrt(num/den), np.sqrt(numq/denq))
    print(cand, "E_A=%.4f F_A=%.4f E_B=%.4f F_B=%.4f" % (
        res['A'][0], res['A'][1], res['B'][0], res['B'][1]))

# per-output-channel rms error of best candidate
yh = np.asarray(d['cand_std__outputs'])
for src, sl in [('A', slice(0,4)), ('B', slice(4,8))]:
    y = np.asarray(d[f'{src}__outputs'])
    err = yh[:,:,sl]-y
    print(src, "per-channel rms err:", np.round(np.sqrt((err**2).mean(axis=(0,1))),4),
          " per-channel std:", np.round(y.std(axis=(0,1)),4))
