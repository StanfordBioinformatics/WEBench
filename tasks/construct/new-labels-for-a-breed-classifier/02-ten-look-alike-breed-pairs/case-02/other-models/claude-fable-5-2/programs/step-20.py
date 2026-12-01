# WHY: final read-back of /work/answer.npz: confirm keys, shapes, dtypes, finiteness and that the stored tensors equal the stated design (row c = mean of the two fc2 breed rows, bias c = mean of the two biases)
import numpy as np
a = np.load('/work/answer.npz')
fc2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]
print(sorted(a.files), a['new_fc2_w'].shape, a['new_fc2_w'].dtype, a['new_fc2_b'].shape, a['new_fc2_b'].dtype)
ok = True
for c,(x,y) in enumerate(pairs):
    ok &= np.array_equal(a['new_fc2_w'][c], 0.5*fc2[x] + 0.5*fc2[y]) and a['new_fc2_b'][c] == 0.5*b2[x] + 0.5*b2[y]
print('matches design exactly:', ok, '| finite:', np.isfinite(a['new_fc2_w']).all() and np.isfinite(a['new_fc2_b']).all(), '| max |w|:', np.abs(a['new_fc2_w']).max(), '| biases:', a['new_fc2_b'])
