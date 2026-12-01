# WHY: Select an already-built candidate, verify its exact A subnetwork algebraically, and prepare independent validation batches.
import numpy as np
import shutil
S=np.load('/work/sources.npz')
C=np.load('/work/keep_A.npz')
for g in range(3):
    for name in ['W_ih','b_ih','b_hh']:
        assert np.array_equal(C[name][80*g:80*g+64],S['A_'+name][64*g:64*g+64])
    assert np.array_equal(C['W_hh'][80*g:80*g+64,:64],S['A_W_hh'][64*g:64*g+64])
    assert np.all(C['W_hh'][80*g:80*g+64,64:]==0)
assert np.array_equal(C['V'][:4,:64],S['A_V'])
assert np.all(C['V'][:4,64:]==0)
assert np.array_equal(C['c'][:4],S['A_c'])
shutil.copyfile('/work/keep_A.npz','/work/answer.npz')
X=np.load('/work/validation_inputs.npy')
for b in range(8):
    np.save(f'/work/validation_{b}.npy',X[3+8*b:3+8*(b+1)])
print('A subnetwork equality verified. Prepared 8 batches of 8 new sequences.')
print('Submitted design uses 79 active units and one zero unit.')
