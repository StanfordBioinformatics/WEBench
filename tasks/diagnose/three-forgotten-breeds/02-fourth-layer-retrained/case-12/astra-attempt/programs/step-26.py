# WHY: Summarize already-returned EXECUTE outputs without fitting or adapting the probes.
import numpy as np
from scipy.special import softmax
outs=[]
for k in range(1,17):
    q=np.load(f'/work/pass_{k}.npz')
    if k==1: print('saved keys',q.files)
    key=[a for a in q.files if 'outputs' in a][0]
    outs.append(q[key])
L=np.concatenate(outs).reshape(-1,16); P=softmax(L,axis=1)
M=L-np.max(np.where(np.eye(16,dtype=bool)[None,:,:],-np.inf,L[:,None,:]),axis=2)
print('j | wins | mean probability | max probability | best margin | median centered logit')
for j in range(16):
    print(j, np.sum(L.argmax(1)==j), *np.round([P[:,j].mean(),P[:,j].max(),M[:,j].max(),
        np.median(L[:,j]-L.mean(1))],4))
print('Probability means by fixed palette index:')
meta=np.load('/work/probe_metadata.npy')
for c in range(8): print(c,np.round(P[meta[:,0]==c].mean(0),3))
np.savez('/work/probe_summary.npz',logits=L,probabilities=P,margins=M)
