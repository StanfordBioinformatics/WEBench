# WHY: localize discrepancy: compare candidate core states and gate preactivations against sources
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)

Z=np.load('/work/pass_5.npz')
hA=Z['A__state']; hB=Z['B__state']; hC=Z['answer__state']
rA=Z['A__reset_gate']; zA=Z['A__update_gate']; nA=Z['A__new_gate']
rC=Z['answer__reset_gate']; zC=Z['answer__update_gate']; nC=Z['answer__new_gate']

# candidate layout: units 0..13 core, 14..29 A gates, 30..43 B gates
actA=[ 1,  7,10,15,17,18,20,33,36,38,45,46,53,54,55,56]
actB=[ 5,  6, 7,15,23,35,36,38,45,47,48,54,58,61]
# candidate A gate positions 14+p
print('A-gate state comparison (candidate units 14..29 vs source units):')
for p,u in enumerate(actA):
    a=hA[:,:255,u]; c=hC[:,:255,14+p]
    print('  src %2d: corr %.5f  slope %.4f  resid %.4g  src std %.4f'%(u,
        np.corrcoef(a.ravel(),c.ravel())[0,1], (a@c)/(a@a), np.linalg.norm(a-c)/np.linalg.norm(a), a.std()))
print('B-gate state comparison (candidate units 30..43):')
for q,u in enumerate(actB):
    a=hB[:,:255,u]; c=hC[:,:255,30+q]
    print('  src %2d: corr %.5f  slope %.4f  resid %.4g  src std %.4f'%(u,
        np.corrcoef(a.ravel(),c.ravel())[0,1], (a@c)/(a@a), np.linalg.norm(a-c)/np.linalg.norm(a), a.std()))
# core state: compare candidate core to reconstructed core projection
# core units implement d in 14-dim basis; check their magnitude
print('candidate core state norms per unit:',np.round(np.linalg.norm(hC[:,:,0:14].reshape(-1,14),axis=0),5))
print('candidate core state absmax:',np.abs(hC[:,:,0:14]).max())
