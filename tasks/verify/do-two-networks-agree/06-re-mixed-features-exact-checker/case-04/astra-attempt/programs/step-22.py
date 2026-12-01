# WHY: Check available mathematical solvers and prepare symbolic graph data for domain-wide MILP verification.
import importlib.util, pickle, numpy as np
for name in ['scipy','highspy','pyscipopt','gurobipy','mip','ortools']:
    print(name, bool(importlib.util.find_spec(name)))
d=pickle.load(open('/work/symbolic.pkl','rb'))
print('symbolic variables',len(d['variables'])-1,'ReLUs',sum(len(h['definitions']) for h in d['history']))
print('group upper ranges',[(float(min(h['ubounds'])),float(max(h['ubounds']))) for h in d['history']])
# Record the best measurement among the already-generated candidates; this does not generate or optimize new points.
best=(0,None,None)
for passno in range(2,15):
    z=np.load('/work/pass_%d.npz'%passno)
    print('result file keys',passno,z.files) if passno==2 else None
    keys=z.files
    a=z[[k for k in keys if 'net_a' in k and 'outputs' in k][0]].ravel()
    b=z[[k for k in keys if 'net_b' in k and 'outputs' in k][0]].ravel()
    j=int(np.argmax(np.abs(a-b)))
    if abs(a[j]-b[j])>best[0]:best=(float(abs(a[j]-b[j])),passno,j)
print('largest tested candidate gap, pass, row',best)
