# WHY: Inspect weight-derived convexity and row bounds to select tractable exact optimization certificates.
import numpy as np
D=np.load('/work/source_arrays.npz'); R=np.load('/work/reduced.npz'); L=np.load('/work/lp_relax.npz')
E,T=R['E'],R['T']
for j in [0,19,35,71,95,105,119,120,141,171,82,157,1,2]:
    print('row',j,'negative/positive',np.sum(E[j]<0),np.sum(E[j]>0),
          'T',T[j], 'E range',E[j].min(),E[j].max())
print('first pair 4,144 surviving changes',[(j,D['W2'][j,4]*abs(R['scales'][4])+D['W2'][j,144]*abs(R['scales'][144])) for j in [82,157]])
print('first bias and directions of singleton groups')
for i in [41,72,124,166]:
    print(i,D['W1'][i],D['b1'][i])
print('solver modules:')
import importlib.util
for name in ['highspy','gurobipy','pyscipopt','z3']:
    print(name,importlib.util.find_spec(name))
