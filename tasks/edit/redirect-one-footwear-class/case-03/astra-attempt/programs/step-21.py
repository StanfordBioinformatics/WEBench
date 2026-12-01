# WHY: Organize saved EXECUTE outputs and a common evaluation panel; no weights are changed or fitted.
import numpy as np, json
ys=[]
for p in range(1,14):
    f=np.load(f'/work/pass_{p}.npz')
    if p==1: print('pass fields',f.files)
    ys.append(f['source__outputs'])
y=np.concatenate(ys)
assert y.shape==(200,10)
pred=y.argmax(1)
merged=np.flatnonzero(pred==5).tolist()
# Deterministic round-robin across the other predicted classes.
others=[]
classes=[0,1,2,3,4,6,7,8]
queues={c:np.flatnonzero(pred==c).tolist() for c in classes}
while len(merged)+len(others)<64:
    for c in classes:
        if queues[c] and len(merged)+len(others)<64:
            others.append(queues[c].pop(0))
panel=np.array(merged+others,dtype=int)
np.savez('/work/reference.npz',outputs=y,pred=pred,panel=panel,merged=np.array(merged))
print('source counts',np.bincount(pred,minlength=10))
print('merged count',len(merged),'other count',len(others))
print('panel chunks')
for q in range(4):print(q,panel[q*16:(q+1)*16].tolist())
print('all merged indices',merged)
