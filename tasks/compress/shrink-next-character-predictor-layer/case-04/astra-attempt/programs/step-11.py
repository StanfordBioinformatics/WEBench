# WHY: Analyze saved EXECUTE outputs only; do not modify or select weights.
import numpy as np
from scipy.special import logsumexp
import hashlib
all_s=[]; all_c=[]
for i in [1,2]:
    f=np.load(f'/work/pass_{i}.npz')
    print('Pass',i,'keys',f.files)
    s=np.asarray(f['source__outputs'],dtype=np.float64)
    c=np.asarray(f['answer__outputs'],dtype=np.float64)
    all_s.append(s); all_c.append(c)
s=np.concatenate(all_s,axis=0)
c=np.concatenate(all_c,axis=0)
ls=s-logsumexp(s,axis=-1,keepdims=True)
lc=c-logsumexp(c,axis=-1,keepdims=True)
kl=np.sum(np.exp(ls)*(ls-lc),axis=-1)
agree=np.argmax(s,axis=-1)==np.argmax(c,axis=-1)
print('Number of evaluated last positions:',len(agree))
print('Top-1 agreement:',agree.mean(),'matches:',agree.sum())
print('Mean KL(source || candidate):',kl.mean())
print('KL by input:',kl)
print('All logits finite:',np.isfinite(s).all() and np.isfinite(c).all())
print('Final file SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
