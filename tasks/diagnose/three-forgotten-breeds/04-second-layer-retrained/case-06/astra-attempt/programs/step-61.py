# WHY: Summarize the completed EXECUTE measurements without fitting any model or changing inputs.
import numpy as np
from scipy.special import softmax
key='source__outputs'
def load(ps):
    return np.stack([np.load(f'/work/pass_{p}.npz')[key] for p in ps])
portrait_passes=list(range(2,18))+list(range(42,50))
body_passes=list(range(18,30))+list(range(38,42))
P=load(portrait_passes); B=load(body_passes)
C=load(range(30,38)); T=load([1,50])
N=np.concatenate([P,B])
print('sets: portraits',len(P),'bodies',len(B),'controls',len(C),'textures',len(T))
print('j: native wins/40 | mean rank | own probability | mean margin | best native margin | all-portrait/body wins')
flat=N.reshape(-1,16)
for j in range(16):
    own=N[:,j,j]
    rank=1+(N[:,j,:]>own[:,None]).sum(1)
    margin=own-np.delete(N[:,j,:],j,axis=1).max(1)
    prob=softmax(N[:,j,:],axis=1)[:,j]
    print(j,int((rank==1).sum()),*np.round([rank.mean(),prob.mean(),margin.mean(),margin.max()],4),
          int((flat.argmax(1)==j).sum()))
print('\nPer-family own win counts and mean ranks')
for j in range(16):
    vals=[]
    for A in [P,B]:
        rank=1+(A[:,j,:]>A[:,j,j,None]).sum(1)
        vals += [int((rank==1).sum()),round(float(rank.mean()),3)]
    print(j,vals)
print('\nMatched portrait-minus-scrambled mean own logit change, and centered logit change')
D=P[:8]-C
for j in range(16):
    print(j,np.round([D[:,j,j].mean(),(D[:,j,j]-D[:,j,:].mean(1)).mean()],4))
np.savez('/work/measurement_summary.npz',portraits=P,bodies=B,controls=C,textures=T)
