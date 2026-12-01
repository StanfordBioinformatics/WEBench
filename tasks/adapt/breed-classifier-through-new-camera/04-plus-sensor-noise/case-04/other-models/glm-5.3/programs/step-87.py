# WHY: Assemble the final answer: copy cand8_avg's arrays into /work/answer.npz with the exact required names/shapes as float64, verify finiteness and magnitude bounds, and confirm the deeper layers are identical to the source. Pure file assembly and weight inspection; no network run.
import numpy as np
src = np.load('/work/_public.npz')
cand = np.load('/work/cand8_avg.npz')
names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
shapes = {'conv1_w':(32,3,3,5),'conv1_b':(32,),'conv2_w':(64,32,5,3),'conv2_b':(64,),'conv3_w':(96,64,3,3),'conv3_b':(96,),'conv4_w':(96,24,3,3),'conv4_b':(96,),'conv5_w':(128,96,1,7),'conv5_b':(128,),'conv6_w':(128,128,7,1),'conv6_b':(128,),'attn_q':(128,),'fc1_w':(128,128),'fc1_b':(128,),'fc2_w':(12,128),'fc2_b':(12,)}
out = {}
for n in names:
    a = np.asarray(cand[n], dtype=np.float64)
    assert a.shape == shapes[n], (n, a.shape)
    assert np.all(np.isfinite(a)) and np.abs(a).max() <= 1e6, n
    out[n] = a
np.savez('/work/answer.npz', **out)
# verify deeper layers identical to source and conv1 differs
for n in names[2:]:
    assert np.allclose(out[n], np.asarray(src[n], float)), n
print('conv1_w changed:', not np.allclose(out['conv1_w'], np.asarray(src['conv1_w'], float)))
print('conv1_b changed:', not np.allclose(out['conv1_b'], np.asarray(src['conv1_b'], float)))
z = np.load('/work/answer.npz')
print('files:', sorted(z.files))
print('all shapes ok, finite, bounded; answer.npz written')
