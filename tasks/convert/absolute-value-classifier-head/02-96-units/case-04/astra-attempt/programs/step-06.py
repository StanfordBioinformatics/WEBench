# WHY: Prepare further EXECUTE inputs and summarize returned outputs; do not run a network.
import numpy as np, hashlib
s=np.load('/work/source_arrays.npz')
x=s['calibration']
for k in range(50):
    np.save(f'/work/validation_{k:02d}.npy',x[8*k:8*k+8])
p=np.load('/work/pass_1.npz')
print("Returned keys:",p.files)
f=p['source__outputs']; g=p['answer__outputs']
err=np.sqrt(np.mean((g-f)**2,axis=1))
N=2.777888055906951
print("Pass 1 relative RMS:",np.sqrt(np.mean(err**2))/N)
print("Pass 1 maximum relative error:",np.max(err)/N)
print("Pass 1 agreements:",int(np.sum(f.argmax(axis=1)==g.argmax(axis=1))),"of",len(f))
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
open('/work/frozen_answer.sha256','w').write(digest)
print("Frozen answer SHA256:",digest)
