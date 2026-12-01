# WHY: Report final permitted measurements and inspect the submission artifact without running a network.
import numpy as np, hashlib, json
from scipy.special import logsumexp
s0=np.load('/work/pass_1.npz')['source__outputs'][:8]
s1=np.load('/work/pass_6.npz')['source__outputs']
source=np.concatenate([s0,s1],axis=0)
candidate=np.load('/work/pass_8.npz')['answer__outputs']
lp=source-logsumexp(source,axis=1,keepdims=True)
lq=candidate-logsumexp(candidate,axis=1,keepdims=True)
kl=np.sum(np.exp(lp)*(lp-lq),axis=1)
agreement=np.mean(source.argmax(1)==candidate.argmax(1))
print('Pass 8: practice endpoint count',len(kl))
print('Top-1 agreement',agreement,'mean KL(source || candidate)',kl.mean())
print('Per-input KL',np.round(kl,5))
f=np.load('/work/answer.npz')
print('Submission keys',f.files)
for k in f.files:
    print(k,f[k].shape,f[k].dtype,'finite',bool(np.isfinite(f[k]).all()))
print('Product numerical rank',np.linalg.matrix_rank(f['A']@f['B']))
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
print('SHA256',digest)
report={'design':'rank-20 robust formal weight-tensor compression',
        'measurement_pass':8,'practice_endpoints':16,
        'top1_agreement':float(agreement),'mean_kl':float(kl.mean()),
        'sha256':digest,'heldout_gates_verified':False}
open('/work/final_measurement.json','w').write(json.dumps(report,indent=2))
