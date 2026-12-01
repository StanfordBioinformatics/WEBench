# WHY: Summarize EXECUTE diagnostics only; the submitted weights are not modified.
import numpy as np
from scipy.special import logsumexp
agreements=[]; kls=[]
for i in [1,2]:
    p=np.load(f'/work/pass_{i}.npz')
    s=p['source__outputs']; c=p['answer__outputs']
    ls=s-logsumexp(s,axis=1,keepdims=True)
    lc=c-logsumexp(c,axis=1,keepdims=True)
    agreements.extend(s.argmax(1)==c.argmax(1))
    kls.extend(np.sum(np.exp(ls)*(ls-lc),axis=1))
print('EXECUTE passes 1-2, practice inputs:',len(agreements))
print('top-1 agreement:',float(np.mean(agreements)))
print('mean KL(source || candidate):',float(np.mean(kls)))
q=np.load('/work/answer.npz')
print('submission keys:',q.files)
print('finite:',all(np.all(np.isfinite(q[k])) for k in q.files))
