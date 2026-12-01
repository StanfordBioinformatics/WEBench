# WHY: Weight-only bounds identify units suitable for a localized ReLU gate.
import numpy as np
D=np.load('/work/head.npz'); A,b,B=D['A'],D['b'],D['B']
eligible=np.flatnonzero(np.argmax(B,axis=0)==1)
print('Units whose outgoing weights favor output 1:')
for j in eligible:
    spread=np.ptp(B[:,j])
    print(j,'positive incoming norm',round(np.linalg.norm(np.maximum(A[j],0)),4),
          'negative norm',round(np.linalg.norm(np.minimum(A[j],0)),4),
          'bias',round(b[j],4),'outgoing',np.round(B[:,j],4),
          'bound factor',round(spread*np.linalg.norm(np.maximum(A[j],0)),5))
print('Globally inactive for nonnegative g:',
      np.flatnonzero((A.max(axis=1)<=0)&(b<=0)))
