# WHY: Verify algebraic construction invariants and the unchanged selected file; no network is run.
import numpy as np, hashlib
a=np.load('/work/answer.npz')
chosen=np.load('/work/design_l12.npz')
d=np.load('/work/design_l12_details.npz')
assert set(a.files)==set(chosen.files)
assert all(np.array_equal(a[k],chosen[k]) for k in a.files)
kz=116
w=a['c5_W'][kz:]
off=w.copy();off[:,:,1,1]=0
assert np.count_nonzero(off)==0
lower=a['c5_b'][kz:]+np.minimum(w[:,:,1,1],0)@d['upper4']
assert lower.min()>.999999
src=np.load('/work/sources.npz')
original_bias=np.r_[src['A_fc_b'][d['fc_keep_A']],src['B_fc_b'][d['fc_keep_B']]]
bias_error=np.max(np.abs(a['fc_b']+a['fc_W'][:,kz:]@a['c5_b'][kz:]-original_bias))
print('Affine preactivation certified lower-bound range:',lower.min(),lower.max())
print('Constant-bias cancellation error:',bias_error)
print('Submission unchanged from design_l12:',True)
print('Parameter count:',sum(a[k].size for k in a.files))
print('SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
