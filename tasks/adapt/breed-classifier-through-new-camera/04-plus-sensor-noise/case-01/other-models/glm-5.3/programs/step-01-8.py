# WHY: Finalize the answer as the w0=0.25, rho=0.8 Wiener-adapted conv1 (all other layers identical to source),
# and verify schema, shapes, dtypes, finiteness, magnitude bounds, and which arrays differ from the source.
import numpy as np

def A(n): return np.asarray(W[n] if isinstance(W, dict) else getattr(W, n))
names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
         'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
shapes = {'conv1_w':(32,3,3,5),'conv1_b':(32,),'conv2_w':(64,32,5,3),'conv2_b':(64,),
          'conv3_w':(96,64,3,3),'conv3_b':(96,),'conv4_w':(96,24,3,3),'conv4_b':(96,),
          'conv5_w':(128,96,1,7),'conv5_b':(128,),'conv6_w':(128,128,7,1),'conv6_b':(128,),
          'attn_q':(128,),'fc1_w':(128,128),'fc1_b':(128,),'fc2_w':(12,128),'fc2_b':(12,)}

src = {n: A(n).astype(np.float64) for n in names}
cand = dict(np.load('/work/cand_w025.npz'))
ans = {}
for n in names:
    v = np.asarray(cand[n], dtype=np.float64).reshape(shapes[n])
    assert np.all(np.isfinite(v)), n
    assert np.abs(v).max() <= 1e6, n
    ans[n] = v
np.savez('/work/answer.npz', **ans)

# verification
chk = np.load('/work/answer.npz')
assert sorted(chk.files) == sorted(names), (sorted(chk.files))
for n in names:
    v = chk[n]
    assert v.shape == shapes[n], (n, v.shape)
    assert v.dtype == np.float64, (n, v.dtype)
    assert np.all(np.isfinite(v))
    assert np.abs(v).max() <= 1e6
diff = [n for n in names if not np.array_equal(chk[n], src[n])]
print('arrays differing from source:', diff)
print('conv1_w max abs diff from source: %.4g' % np.abs(chk['conv1_w']-src['conv1_w']).max())
print('conv1_b identical:', np.array_equal(chk['conv1_b'], src['conv1_b']))
print('all checks passed; conv1_w absmax %.4g' % np.abs(chk['conv1_w']).max())
