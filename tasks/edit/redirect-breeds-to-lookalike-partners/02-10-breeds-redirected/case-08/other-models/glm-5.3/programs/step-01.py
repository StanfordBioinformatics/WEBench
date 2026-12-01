# WHY: Build the new output layer from the given fc2 weights only. For each
# redirect pair (s,t): merge the source breed's row into the target row
# (sum-merge = log-probability merge of the two classes; the t-vs-s
# discriminative part w_t - w_s cancels, leaving the union direction that
# scores both breeds' photos high). Source rows are switched off with a large
# negative bias because no photograph may ever be predicted as a redirected
# breed again. All 20 units are kept.
import numpy as np, os

def get_arrays():
    try:
        w = W  # preloaded read-only arrays
        if hasattr(w, 'files'):
            return {k: np.array(w[k]) for k in w.files}
        return {k: np.array(w[k]) for k in w}
    except NameError:
        pass
    for f in sorted(os.listdir('/work')):
        if f.endswith('.npz'):
            z = np.load('/work/' + f)
            d = {k: z[k] for k in z.files}
            if 'fc2_w' in d:
                return d
    raise RuntimeError('weights not found')

A = get_arrays()
fc2_w = np.array(A['fc2_w'], dtype=np.float64)
fc2_b = np.array(A['fc2_b'], dtype=np.float64)
redirect = np.array(A['redirect'], dtype=np.int64)
print('fc2_w', fc2_w.shape, 'fc2_b', fc2_b.shape, 'redirect', redirect.shape)
print('redirect pairs (source->target):\n', redirect)

src = redirect[:, 0]
tgt = redirect[:, 1]
assert len(set(src.tolist())) == 10 and len(set(tgt.tolist())) == 10
assert set(src.tolist()).isdisjoint(set(tgt.tolist())), 'source/target overlap'
assert set(src.tolist()) | set(tgt.tolist()) == set(range(20))

new_w = np.zeros_like(fc2_w)
new_b = np.zeros_like(fc2_b)
for s, t in redirect:
    new_w[t] = fc2_w[t] + fc2_w[s]
    new_b[t] = fc2_b[t] + fc2_b[s]
for s in src:
    new_w[s] = 0.0
    new_b[s] = -10000.0

print('old row norms:', np.round(np.linalg.norm(fc2_w, axis=1), 2))
print('new row norms:', np.round(np.linalg.norm(new_w, axis=1), 2))
print('new biases:', np.round(new_b, 2))
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.abs(new_w).max() <= 1e6 and np.abs(new_b).max() <= 1e6
assert new_w.shape == (20, 128) and new_b.shape == (20,)

np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)

# two random standardised-pixel inputs for a pure mechanics check via EXECUTE
rng = np.random.default_rng(0)
X = np.clip(rng.normal(0, 1, size=(2, 3, 64, 64)), -2.5, 2.5)
np.save('/work/check_inputs.npy', X.reshape(2, -1).astype(np.float64))
print('saved /work/answer.npz and /work/check_inputs.npy')
