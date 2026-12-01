# WHY: Descriptive comparisons of completed, fixed probe suites; no fitting or further network computation.
import numpy as np, json
from scipy.special import softmax
def load_pass(p):
    z=np.load(f'/work/pass_{p}.npz')
    return z[next(k for k in z.files if 'outputs' in k)]
A=np.concatenate([load_pass(p) for p in range(17,25)]).reshape(8,16,8)
labels=json.load(open('/work/atlas_labels.json'))
cat=[0,3,4,7]
print("Atlas: mean cat-conditional probabilities [0,3,4,7]")
for i,label in enumerate(labels[:12]):
    print(i,label,np.round(softmax(A[:,i,cat],axis=-1).mean(0),3))
D=np.concatenate([load_pass(p) for p in range(25,33)]).reshape(32,4,8)
np.save('/work/shaded_dog_logits.npy',D)
dog=[1,2,5,6]
for name,sl in [('front',slice(0,16)),('side',slice(16,32))]:
    q=D[sl][:,:,dog]
    print(name,"mean dog-conditional probabilities [1,2,5,6], rows Basset,Beagle,Cocker,Setter:")
    print(np.round(softmax(q,axis=-1).mean(0),3))
    contrast=(D[sl,0,5]-D[sl,0,6])-(D[sl,1,5]-D[sl,1,6])
    print("Matched Basset-vs-Beagle contrast in (unit5-unit6):",
          "mean",round(float(contrast.mean()),4),
          "range",np.round([contrast.min(),contrast.max()],4),
          "positive count",int((contrast>0).sum()),"of",len(contrast))
print("All supplied arrays remain read-only:",all(not np.asarray(W[k]).flags.writeable for k in W))
