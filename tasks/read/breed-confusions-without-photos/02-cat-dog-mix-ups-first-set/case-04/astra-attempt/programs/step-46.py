# WHY: Summarize fixed control measurements and examine weight-column structure without fitting to behavior.
import numpy as np
from scipy.special import softmax
L=np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in range(25,35)]).reshape(5,4,8,8)
P=softmax(L,axis=-1)
print("Control mean probabilities by morphology:\n",np.round(P.mean((0,1)),3))
for c,name in enumerate(['white','gray','tan','black']):
    print(name,"Persian/Pit morphology probabilities:\n",np.round(P[:,c,[4,1],:].mean(0),3))
print("Persian control logits 1 and 4 by framing/color:\n",np.round(L[:,:,4][:,:,[1,4]],2))
A=np.asarray(W['fc2_w']);F=np.asarray(W['fc1_w'])
importance=np.linalg.norm(F,axis=1)**2
print("fc1 row norm quantiles",np.quantile(np.sqrt(importance),[0,.1,.5,.9,1]))
for mode in ['row_norm','column_variance','both']:
    G=np.zeros((8,8))
    for t in range(128):
        ix=np.argsort(A[:,t])[::-1];a,b=ix[:2]
        v=max(0,A[b,t]-A[ix[2],t])
        if mode in ['row_norm','both']:v*=importance[t]
        if mode in ['column_variance','both']:v*=np.var(A[:,t])
        G[a,b]+=v;G[b,a]+=v
    G/=G.max()
    print(mode,"positive co-support normalized:\n",np.round(G,2))
for pair in [(1,6),(1,4),(3,4),(3,5)]:
    ix=[]
    for t in range(128):
        if set(np.argsort(A[:,t])[-2:])==set(pair):
            ix.append((t,round(float(np.linalg.norm(F[t])),3),
                       round(float(np.std(A[:,t])),3)))
    print(pair,ix)
np.save('/work/probes/control_logits.npy',L)
