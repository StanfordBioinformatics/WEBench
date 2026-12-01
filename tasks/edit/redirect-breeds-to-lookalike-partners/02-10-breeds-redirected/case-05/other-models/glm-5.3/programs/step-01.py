# WHY: Locate the pretrained arrays and build /work/answer.npz: merge each
# redirected breed's trained row into its target's row (first-order surrogate
# of the retrained merged LR head), and silence the 10 redirected units.
import numpy as np, os

def get(name):
    for attempt in (
        lambda: W[name],
        lambda: getattr(W, name),
        lambda: globals()[name],
    ):
        try:
            return np.asarray(attempt())
        except Exception:
            pass
    for f in sorted(os.listdir('/work')):
        if f.endswith('.npz'):
            try:
                z = np.load(os.path.join('/work', f))
                if name in z.files:
                    return np.asarray(z[name])
            except Exception:
                pass
    raise KeyError(name)

fc2_w = np.asarray(get('fc2_w'), dtype=np.float64)
fc2_b = np.asarray(get('fc2_b'), dtype=np.float64)
red = np.asarray(get('redirect'))
print('fc2_w', fc2_w.shape, 'fc2_b', fc2_b.shape, 'redirect', red.shape, red.tolist())
red = red.astype(np.int64)
s_list = list(red[:,0]); t_list = list(red[:,1])
assert len(set(s_list)) == 10 and len(set(t_list)) == 10
assert not (set(s_list) & set(t_list))
assert set(s_list) | set(t_list) == set(range(20))
assert fc2_w.shape == (20,128) and fc2_b.shape == (20,)

new_w = np.zeros((20,128)); new_b = np.zeros(20)
for s, t in zip(s_list, t_list):
    new_w[t] = fc2_w[t] + fc2_w[s]
    new_b[t] = fc2_b[t] + fc2_b[s]
for s in s_list:
    new_w[s] = 0.0
    new_b[s] = -999999.0
assert np.all(np.isfinite(new_w)) and np.all(np.isfinite(new_b))
assert np.max(np.abs(new_w)) <= 1e6 and np.max(np.abs(new_b)) <= 1e6
np.savez('/work/answer.npz', new_fc2_w=new_w.astype(np.float64), new_fc2_b=new_b.astype(np.float64))
z = np.load('/work/answer.npz')
print('saved:', z.files, z['new_fc2_w'].shape, z['new_fc2_w'].dtype, z['new_fc2_b'].shape, z['new_fc2_b'].dtype)
print('merged (target) rows:', sorted(t_list))
print('silenced rows:', sorted(s_list))
print('orig row norms:', np.round(np.linalg.norm(fc2_w,axis=1),3).tolist())
print('new  row norms:', np.round(np.linalg.norm(new_w,axis=1),3).tolist())
print('orig biases:', np.round(fc2_b,3).tolist())
print('new  biases:', np.round(new_b,3).tolist())
