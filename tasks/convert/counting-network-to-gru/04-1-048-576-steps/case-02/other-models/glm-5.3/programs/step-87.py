# WHY: Prepare a short diagnostic input (seq0 first 250 steps) and compute the expected state trajectory from the decoded mechanism for comparison.
import numpy as np
X = np.load('/work/inputs_rand8x512.npy')
np.save('/work/diag_input.npy', X[:1,:250,:])
print("saved diag input", X[:1,:250,:].shape)
# expected: compute C, P, wires for seq0 from the decoded mechanism (my own design calc)
table = {
 ('v4','--'):'v41',('v4','-+'):'v40',('v4','+-'):'v22',('v4','++'):'v45',
 ('v5','--'):'v31',('v5','-+'):'v16',('v5','+-'):'v4',('v5','++'):'v49',
 ('v6','--'):'v41',('v6','-+'):'v40',('v6','+-'):'v22',('v6','++'):'v45',
 ('v16','--'):'v41',('v16','-+'):'v40',('v16','+-'):'v22',('v16','++'):'v45',
 ('v22','--'):'v41',('v22','-+'):'v40',('v22','+-'):'v22',('v22','++'):'v45',
 ('v23','--'):'v31',('v23','-+'):'v16',('v23','+-'):'v4',('v23','++'):'v49',
 ('v26','--'):'v37',('v26','-+'):'v44',('v26','+-'):'v6',('v26','++'):'v26',
 ('v28','--'):'v41',('v28','-+'):'v40',('v28','+-'):'v22',('v28','++'):'v45',
 ('v31','--'):'v5',('v31','-+'):'v42',('v31','+-'):'v23',('v31','++'):'v28',
 ('v37','--'):'v41',('v37','-+'):'v40',('v37','+-'):'v22',('v37','++'):'v45',
 ('v40','--'):'v31',('v40','-+'):'v16',('v40','+-'):'v4',('v40','++'):'v49',
 ('v41','--'):'v37',('v41','-+'):'v44',('v41','+-'):'v6',('v41','++'):'v26',
 ('v42','--'):'v31',('v42','-+'):'v16',('v42','+-'):'v4',('v42','++'):'v49',
 ('v44','--'):'v5',('v44','-+'):'v42',('v44','+-'):'v23',('v44','++'):'v28',
 ('v45','--'):'v31',('v45','-+'):'v16',('v45','+-'):'v4',('v45','++'):'v49',
 ('v49','--'):'v31',('v49','-+'):'v16',('v49','+-'):'v4',('v49','++'):'v49',
}
startmap = {'++':'v49','+-':'v4','-+':'v16','--':'v31'}
cntgrp = {'v4':1,'v5':1,'v6':1,'v16':1,'v22':1,'v23':1,'v26':0,'v28':1,'v31':0,'v37':1,'v40':1,'v41':0,'v42':1,'v44':0,'v45':1,'v49':1}
s=0; T=250
w_prev=None; C=0.0; Pm2=0.0
expC = []; expP = []; expW = []
for t in range(1,T+1):
    x = X[s,t-1]
    key = ('+' if x[0]>0 else '-') + ('+' if x[1]>0 else '-')
    w = startmap[key] if w_prev is None else table[(w_prev,key)]
    base = C + (cntgrp[w_prev] if w_prev else 0.0) - 139*Pm2
    C = max(0.0,base); P = max(0.0,base-138)
    expC.append(C); expP.append(P); expW.append(w)
    Pm2=P; w_prev=w
np.save('/work/exp_C.npy', np.array(expC)); np.save('/work/exp_P.npy', np.array(expP))
print("expected pulse steps:", [t+1 for t in range(T) if expP[t]>0])
print("expected C at t=185..192:", [(t+1, expC[t]) for t in range(184,192)])
