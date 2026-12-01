# WHY: Cross-check the already constructed algebraic candidate using only EXECUTE-returned activations.
import numpy as np, collections
D=np.load('/work/weights.npz')
E=np.load('/work/pass_1.npz')
print('returned keys',E.files)
H=E['source__hidden2']
inactive=np.flatnonzero(np.max(H,axis=0)==0)
print('rows never positive in pass 1',inactive.tolist())
P=H*D['W3']
# Opposite output-contribution signatures are necessary for silent second-layer pairs.
sig=collections.defaultdict(list)
for j in range(1536):
    sig[tuple(P[:,j])].append(j)
matches=[]
for j in range(1536):
    if np.max(H[:,j])>0:
        for k in sig.get(tuple(-P[:,j]),[]):
            if j<k: matches.append((j,k))
print('nonzero exact opposite signatures',matches)
print('witness values',[(int(j),float(H[i,j])) for i,j in enumerate(np.load('/work/live_witness_rows.npy'))])
print('proportional-pair activation residual',np.max(abs(H[:,364]-2*H[:,145])))
np.save('/work/pass1_unobserved.npy',inactive)
