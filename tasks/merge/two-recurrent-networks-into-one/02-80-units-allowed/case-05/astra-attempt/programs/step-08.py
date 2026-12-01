# WHY: Analyze EXECUTE pass 1 for validation only; no candidate weights are changed or fitted.
import numpy as np
P=np.load('/work/pass_1.npz'); L=np.load('/work/linear_analysis.npz')
T=np.load('/work/shared_map.npz')['T']
print('Result keys:',P.files)
for p,sl in [('A',slice(0,4)),('B',slice(4,8))]:
    y=P[p+'__outputs']; yh=P['answer__outputs'][:,:,sl]
    for name,ts in [('all',slice(None)),('final quarter',slice(192,None))]:
        a=y[:,ts]; e=yh[:,ts]-a
        d=a-a.mean(axis=(0,1))
        print(p,name,'normalized error',np.sqrt(np.sum(e*e)/np.sum(d*d)),
              'max abs error',abs(e).max(),'output RMS variation',np.sqrt(np.mean(d*d)))
A=P['A__state'][:,:,L['A_lin']]
B=P['B__state'][:,:,L['B_lin']]
mapped=A@T.T
print('Constant-gate states: A max',abs(A).max(),'B max',abs(B).max(),
      'map residual RMS',np.sqrt(np.mean((mapped-B)**2)),'map max residual',abs(mapped-B).max())
print('Retained A state max difference',np.max(abs(P['answer__state'][:,:,:64]-P['A__state'])))
