# WHY: Prepare supplied-input batches for permitted EXECUTE diagnostics and record the committed file hash.
import numpy as np, hashlib, json
x=np.load('/work/fewshot_x.npy')
paths=[]
for j in range(10):
    path=f'/work/diagnostic_{j:02d}.npy'
    np.save(path,x[j*5:(j+1)*5])
    paths.append(path)
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
with open('/work/commitment.json','w') as f:
    json.dump({'sha256':digest,'diagnostic_batches':paths,
               'selection':'fixed analytic adapter; no diagnostic-based tuning'},f)
print('Committed SHA256:',digest)
print('Prepared',len(paths),'batches of five supplied inputs.')
