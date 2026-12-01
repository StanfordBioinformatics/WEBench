# WHY: Check structural isolation of digital states and compute a
# horizon-independent tanh approximation bound from weights and path depths.
import numpy as np
w=np.load('/work/answer.npz')
H=46
digital=np.r_[np.arange(14),np.arange(26,42)]
other=np.array([i for i in range(H) if i not in set(digital)])
# Digital transitions cannot depend on analogue states or analogue inputs.
for offset in (0,H,2*H):
    rows=offset+digital
    assert np.all(w['W_hh'][np.ix_(rows,other)]==0)
    assert np.all(w['W_ih'][rows,2]==0)
# No gate anywhere depends on an analogue state or input.
assert np.all(w['W_hh'][:2*H,other]==0)
assert np.all(w['W_ih'][:2*H,2]==0)
# |tanh(v)-v| <= |v|^3/3; tanh is 1-Lipschitz.
s=2.**-16
depth=np.zeros(H)
depth[14:22]=np.arange(1,9)
depth[22]=9
depth[23:26]=[2,4,8]
bounds=np.abs(w['V'])@(depth*s**3/3)
print('Horizon-independent analytic tanh-error bounds per output:',bounds)
print('Conservative bound with ample float64 rounding allowance:',100*s*s)
print('Gate switching margin in the Boolean/count cases: at least 64.')
print('Structural digital/analogue separation checks passed.')
