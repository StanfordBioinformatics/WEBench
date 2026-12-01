# WHY: Build the new output layer as row-sums of the source fc2 rows for each
# target class (new_logits[c] = logit_{i} + logit_{j} for the class's two breed
# units), i.e. new_fc2_w[c] = fc2_w[i]+fc2_w[j], new_fc2_b[c] = fc2_b[i]+fc2_b[j].
# This is the natural linear surrogate on the same h features for the union class
# score logsumexp(l_i, l_j); it needs no data fitting, only the given weights.
# Also print weight-space diagnostics and save 2 random inputs for an EXECUTE
# sanity pass (plumbing/shape check only, no fitting).
import numpy as np, os

def getarr(name):
    w = globals().get('W', None)
    if w is not None:
        try:
            if name in w:
                return np.asarray(w[name], dtype=np.float64)
        except TypeError:
            pass
    if name in globals():
        return np.asarray(globals()[name], dtype=np.float64)
    p = '/work/%s.npy' % name
    if os.path.exists(p):
        return np.load(p).astype(np.float64)
    if os.path.exists('/work/W.npz'):
        with np.load('/work/W.npz') as d:
            return d[name].astype(np.float64)
    raise KeyError(name)

fc2_w = getarr('fc2_w'); fc2_b = getarr('fc2_b')
print('fc2_w', fc2_w.shape, fc2_b.shape, 'dtypes', fc2_w.dtype, fc2_b.dtype)

# target class -> (unit i, unit j) from the task statement
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]

new_w = np.stack([fc2_w[i] + fc2_w[j] for (i, j) in pairs]).astype(np.float64)
new_b = np.array([fc2_b[i] + fc2_b[j] for (i, j) in pairs], dtype=np.float64)

assert new_w.shape == (10, 128) and new_b.shape == (10,)
assert np.all(np.isfinite(new_w)) and np.all(np.isfinite(new_b))
print('max |new_w| = %.3g, max |new_b| = %.3g' % (np.abs(new_w).max(), np.abs(new_b).max()))

np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
with np.load('/work/answer.npz') as d:
    print('saved keys:', sorted(d.files), d['new_fc2_w'].shape, d['new_fc2_b'].shape, d['new_fc2_w'].dtype)

# diagnostics (weights only): row norms, within-pair cosine, biases
rn = np.linalg.norm(fc2_w, axis=1)
G = fc2_w @ fc2_w.T / np.outer(rn, rn)
off = G[np.triu_indices(20, 1)]
for c, (i, j) in enumerate(pairs):
    print('class %d units (%2d,%2d): norms %6.2f %6.2f cos %+0.3f biases %+7.2f %+7.2f'
          % (c, i, j, rn[i], rn[j], G[i, j], fc2_b[i], fc2_b[j]))
print('mean off-diagonal cosine: %+.3f' % off.mean())

# two deterministic random inputs (standardized-pixel scale) for a sanity EXECUTE pass
rng = np.random.default_rng(0)
X = rng.normal(0.0, 1.0, size=(2, 3, 64, 64))
np.save('/work/inputs.npy', X)
print('saved /work/inputs.npy', X.shape)
