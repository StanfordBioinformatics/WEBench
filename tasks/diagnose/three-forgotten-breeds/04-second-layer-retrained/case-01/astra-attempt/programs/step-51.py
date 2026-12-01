# WHY: Summarize measured logits from the fixed portrait suite; no model, weights, or response-matching optimizer is run.
import numpy as np
from scipy.special import softmax
portrait_passes=[9,10,11]+list(range(15,23))+list(range(25,38))
assert len(portrait_passes)==24
def rd(p):
    z=np.load(f'/work/pass_{p}.npz');return z['source__outputs']
L=np.stack([rd(p) for p in portrait_passes])
P=softmax(L,axis=2)
avg=P.mean(0)
np.savez('/work/portrait_results.npz',passes=np.array(portrait_passes),logits=L,probabilities=P)
names=['Abyssinian','American Bulldog','Beagle','Bengal','Bombay','British Shorthair','Chihuahua','Egyptian Mau','Havanese','Japanese Chin','Keeshond','Miniature Pinscher','Newfoundland','Ragdoll','Russian Blue','Scottish Terrier']
print('Construction index / own probability mean & median / own top-logit count / mean own margin / most frequent outputs')
for j in range(16):
    own=P[:,j,j]
    other=L[:,j,:].copy();other[:,j]=-np.inf
    margin=L[:,j,j]-other.max(1)
    counts=np.bincount(L[:,j].argmax(1),minlength=16)
    top=np.argsort(-counts)[:4]
    print(j,names[j],np.round([own.mean(),np.median(own),np.sum(margin>0),margin.mean()],4),
          [(int(k),int(counts[k])) for k in top if counts[k]>0])
print('\nMean probability by portrait construction (rows) and output (columns):')
print(np.round(avg,3))
# Inventory precisely which prebuilt templates have been measured.
template_passes={0:12,1:13,2:14,12:23,16:24}
np.savez('/work/probe_inventory.npz',
         portrait_passes=np.array(portrait_passes),
         texture_passes=np.arange(1,9),
         template_indices=np.array(list(template_passes)),
         template_passes=np.array(list(template_passes.values())))
print('Measured template indices:',list(template_passes))
