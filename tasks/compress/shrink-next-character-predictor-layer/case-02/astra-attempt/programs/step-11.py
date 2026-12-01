# WHY: Analyze only EXECUTE-returned logits and metadata; do not modify or select weights.
import numpy as np
from scipy.special import logsumexp
p=np.load('/work/pass_1.npz',allow_pickle=False)
print('saved keys',p.files)
for k in p.files:
    print(k,p[k].shape,p[k].dtype)
s=p['source__outputs'].astype(float)
c=p['answer__outputs'].astype(float)
ls=s-logsumexp(s,axis=1,keepdims=True)
lc=c-logsumexp(c,axis=1,keepdims=True)
kl=np.sum(np.exp(ls)*(ls-lc),axis=1)
agree=s.argmax(1)==c.argmax(1)
print('agreement',agree,agree.mean())
print('KL',kl,'mean',kl.mean())
