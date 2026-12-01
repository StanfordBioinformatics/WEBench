# WHY: compare candidate gate-unit states against source gate-unit states (flattened arrays)
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)

Z=np.load('/work/pass_5.npz')
hA=Z['A__state']; hB=Z['B__state']; hC=Z['answer__state']
actA=[ 1,  7,10,15,17,18,20,33,36,38,45,46,53,54,55,56]
actB=[ 5,  6,  7,15,23,35,36,38,45,47,48,54,58,61]

print('A-gate states (candidate 14..29 vs source):')
for p,u in enumerate(actA):
    a=hA[:,:,u].ravel(); c=hC[:,:,14+p].ravel()
    print('  src %2d: corr %.6f  slope %.4f  rel resid %.4g  src std %.4f cand std %.4f'%(u,
        np.corrcoef(a,c)[0,1], (a@c)/(a@a), np.linalg.norm(a-c)/np.linalg.norm(a), a.std(), c.std()))
print('B-gate states (candidate 30..43 vs source):')
for q,u in enumerate(actB):
    a=hB[:,:,u].ravel(); c=hC[:,:,30+q].ravel()
    print('  src %2d: corr %.6f  slope %.4f  rel resid %.4g  src std %.4f cand std %.4f'%(u,
        np.corrcoef(a,c)[0,1], (a@c)/(a@a), np.linalg.norm(a-c)/np.linalg.norm(a), a.std(), c.std()))
print('candidate core state norms:',np.round(np.linalg.norm(hC[:,:,0:14].reshape(-1,14),axis=0),6))
print('candidate core absmax: %.4g'%np.abs(hC[:,:,0:14]).max())
