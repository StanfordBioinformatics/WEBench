# WHY: Audit the unresolved first-layer pair against the region identities and remove repeated NPZ-loading overhead.
import numpy as np
from pathlib import Path
D=np.load('/work/weights.npz'); A=np.column_stack((D['W1'],D['b1'])); W2=D['W2']
mask=np.load('/work/first_pair_mask.npy'); covered=np.load('/work/covered_active.npy')
print('pair 347,890 remaining',mask[347,890],'covered',covered[[347,890]])
print('incoming exact half relation',np.array_equal(A[890],.5*A[347]))
for ci in [0,2,3,4]:
    cell=np.load(f'/work/cell_{ci}.npz')
    print('cell',ci,'pair active',cell['active'][[347,890]])
    for j in cell['cross'][:,0].astype(int):
        Q=cell['Q']; a=A*cell['active'][:,None]
        p=np.argmax(abs(Q[j])); cc=[k for k in range(13) if k!=p]
        P=Q[j,p]*a[:,cc]-a[:,p,None]*Q[j,cc]
        R=W2[j,:,None]*P
        print(' kink',j,'pair projected residual max',np.max(abs(R[347]+R[890])),
              'column weighted sum',W2[j,347]+.5*W2[j,890])
ix=np.argwhere(np.triu(mask,1))
extra=[(int(i),int(k)) for i,k in ix if covered[i] or covered[k]]
print('surviving pairs involving covered units',extra[:50], 'count',len(extra))
p=Path('/work/region_proof.py')
text=p.read_text().replace("A=np.column_stack((D['W1'],D['b1']))",
    "A=np.column_stack((D['W1'],D['b1']))\nWW=D['W2']; LO=D['lo']; HI=D['hi']")
text=text.replace("D['W2']", "WW").replace("D['lo']", "LO").replace("D['hi']", "HI")
text=text.replace("WW=WW; LO=LO; HI=HI","WW=D['W2']; LO=D['lo']; HI=D['hi']")
p.write_text(text)
print('cached weights in region proof module')
