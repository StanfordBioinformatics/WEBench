# WHY: sanity-check the submitted file's internal behaviour (pass 9) against the sources' measured states (pass 1): small-signal range of the 14 filter units, tracking of the copied gated units, and reproducibility of pass-5 outputs
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=250)
D1 = np.load('/work/pass_1.npz'); D5 = np.load('/work/pass_5.npz'); D9 = np.load('/work/pass_9.npz')
S = {p: dict(np.load('/work/lin_'+p+'.npz')) for p in 'AB'}
st = D9['answer__state']
print('answer outputs identical to candidate j run in pass 5:', float(np.abs(D9['answer__outputs']-D5['cand14j__outputs']).max()))
hL = st[:, :, 30:]
print('filter units: max |h| %.3e, rms per unit' % np.abs(hL).max(), np.sqrt((hL**2).mean((0, 1))))
hA = D1['A__state'][:, :, S['A']['N']]; hB = D1['B__state'][:, :, S['B']['N']]
eA = st[:, :, :16]-hA; eB = st[:, :, 16:30]-hB
print('A gated units: rms state error per unit', np.sqrt((eA**2).mean((0, 1)))); print('   relative to state std', np.sqrt((eA**2).mean((0, 1)))/hA.reshape(-1, 16).std(0))
print('B gated units: rms state error per unit', np.sqrt((eB**2).mean((0, 1)))); print('   relative to state std', np.sqrt((eB**2).mean((0, 1)))/hB.reshape(-1, 14).std(0))
print('max abs state error A %.4f B %.4f' % (np.abs(eA).max(), np.abs(eB).max()))
a = np.load('/work/answer.npz')
print({k: (a[k].shape, str(a[k].dtype), float(np.abs(a[k]).max())) for k in a.files})
