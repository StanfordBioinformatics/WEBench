# WHY: Analyze outputs already returned by EXECUTE and prepare unchanged calibration inputs for further validation.
import numpy as np
p=np.load('/work/pass_1.npz')
print('Pass 1 keys',p.files)
y=p['source__outputs']; yh=p['answer__outputs']
err=np.sqrt(np.mean((y-yh)**2,axis=1))
N=2.821890796522425
print('per-vector RMS errors',err)
print('relative overall RMS',np.sqrt(np.mean(err**2))/N)
print('agreements',int(np.sum(y.argmax(axis=1)==yh.argmax(axis=1))),'of',len(y))
h=p['source__hidden']
inactive=[6,25,26,108,126]
active=[16,23,33,62,72,77,100,102,104,105,116]
print('omitted inactive preactivation ranges',
      [(i,float(h[:,i].min()),float(h[:,i].max())) for i in inactive])
print('linearized active preactivation ranges',
      [(i,float(h[:,i].min()),float(h[:,i].max())) for i in active])
s=np.load('/work/source_arrays.npz')
ids=np.load('/work/validation_indices.npy')
for j in range(1,50):
    np.save(f'/work/validation_{j}.npy',s['calibration'][ids[8*j:8*j+8]])
print('Prepared 50 disjoint 8-vector batches.')
