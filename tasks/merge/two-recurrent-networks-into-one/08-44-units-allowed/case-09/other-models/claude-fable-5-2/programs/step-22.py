# WHY: finalise the optimised 14-state filter (closed-form optimal readout, DC folding), print predicted error breakdown (stationary/transient, direct/gate rows), and build the merged candidate file
import numpy as np, sys
sys.path.insert(0, '/work'); import jopt, builder as B_
np.set_printoptions(precision=4, suppress=True, linewidth=250)
wrow = np.load('/work/wrow_infl.npy'); k = 14
O = jopt.setup(wrow, k)
S = {p: dict(np.load('/work/lin_'+p+'.npz')) for p in 'AB'}; nNA = len(S['A']['N']); nNB = len(S['B']['N'])
rA_P = slice(0, 3*nNA); rA_V = slice(3*nNA, 3*nNA+4); rB_P = slice(3*nNA+4, 3*nNA+4+3*nNB); rB_V = slice(3*nNA+4+3*nNB, 3*nNA+8+3*nNB)
def report(R, name):
    st, tr = O['rowerr'](R); tot = st+tr
    print('---', name, ' J = %.4e (stationary %.4e, transient %.4e)' % ((wrow*tot).sum(), (wrow*st).sum(), (wrow*tr).sum()), ' max|eig| %.4f' % np.abs(np.linalg.eigvals(R['Fr'])).max(), '|d|max %.3f' % np.abs(R['d']).max())
    print('  first-order predicted E_A %.4f (direct part %.4f)  E_B %.4f (direct part %.4f)' % (np.sqrt((wrow*tot)[:rA_V.stop].sum()), np.sqrt((wrow*tot)[rA_V].sum()), np.sqrt((wrow*tot)[rB_P.start:].sum()), np.sqrt((wrow*tot)[rB_V].sum())))
    print('  predicted F-type (stationary only) A %.4f B %.4f' % (np.sqrt((wrow*st)[:rA_V.stop].sum()), np.sqrt((wrow*st)[rB_P.start:].sum())))
    print('  V-row abs err std A', np.sqrt(tot[rA_V]), 'B', np.sqrt(tot[rB_V]))
    for nm, rs, nn in (('A', rA_P, nNA), ('B', rB_P, nNB)):
        e = np.sqrt(tot[rs]).reshape(3, nn)
        print('  gates %s abs err std: r max %.4f mean %.4f | z max %.4f mean %.4f | n max %.4f mean %.4f' % (nm, e[0].max(), e[0].mean(), e[1].max(), e[1].mean(), e[2].max(), e[2].mean()))
thA = np.load('/work/opt_infl_A.npz')['theta']; thB = np.load('/work/opt_infl_B.npz')['theta']
RA = O['finalize'](thA); report(RA, 'optimised (start: weighted BT)')
RB = O['finalize'](thB); report(RB, 'optimised (start: 13+1 structured)')
# reference: candidate u under the same predicted-error formula
Ru = dict(np.load('/work/red14u.npz')); report(dict(Fr=Ru['Fr'], Grx=Ru['Grx'], qstar=Ru['qstar'], Cr=Ru['Cr'], d=Ru['d']), 'candidate u (uniform BT) for reference')
print('eig Fr (optimised A):', np.sort_complex(np.linalg.eigvals(RA['Fr'])))
net = B_.build(W, ['A', 'B'], RA['Fr'], RA['Grx'], RA['gr'], RA['Cr'], RA['d'])
np.savez('/work/cand14j.npz', **net); np.savez('/work/red14j.npz', **RA)
print({k_: (v_.shape, float(np.abs(v_).max())) for k_, v_ in net.items()})
