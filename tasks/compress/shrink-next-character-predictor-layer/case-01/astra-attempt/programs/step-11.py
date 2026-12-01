# WHY: Summarize EXECUTE's saved outputs without evaluating a network or modifying the submission.
import numpy as np
from scipy.special import logsumexp
z=np.load('/work/pass_1.npz')
print('Saved keys:',z.files)
s=np.asarray(z['source__outputs'],dtype=np.float64)
c=np.asarray(z['answer__outputs'],dtype=np.float64)
ls=s-logsumexp(s,axis=-1,keepdims=True)
lc=c-logsumexp(c,axis=-1,keepdims=True)
kl=np.sum(np.exp(ls)*(ls-lc),axis=-1)
agree=np.argmax(s,axis=-1)==np.argmax(c,axis=-1)
print('Number of last-position comparisons:',len(agree))
print('Agreement:',agree.mean(),'per sample:',agree.astype(int))
print('Mean KL(source || candidate):',kl.mean(),'per sample:',kl)
