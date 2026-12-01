# WHY: Descriptively summarize saved EXECUTE outputs; no fitting, search, or network evaluation.
import numpy as np
from scipy.special import softmax
Y=[]
for p in range(1,17):
    z=np.load(f'/work/pass_{p}.npz')
    if p==1: print("Saved result keys:",z.files)
    key=next(k for k in z.files if 'outputs' in k)
    Y.append(z[key])
Y=np.concatenate(Y).reshape(32,8,8)
np.save('/work/portrait_logits.npy',Y)
print("Mean logits by rendered breed:")
print(np.round(Y.mean(0),3))
print("Mean softmax by rendered breed:")
print(np.round(softmax(Y,axis=-1).mean(0),3))
for inds in [[0,3,4,7],[1,2,5,6]]:
    print("quad",inds)
    a=Y[:,inds,:][:,:,inds]
    print("Mean within-quad probabilities",np.round(softmax(a,axis=-1).mean(0),3))
    print("Mean logits, subtracting row and column means (descriptive contrasts):")
    b=a.mean(0); b=b-b.mean(0,keepdims=True)-b.mean(1,keepdims=True)+b.mean()
    print(np.round(b,3))
print("Dog logit difference unit5 minus unit6, mean by rendered breed:")
print(np.round((Y[:,:,5]-Y[:,:,6]).mean(0),3))
print("Cat logit difference unit0 minus unit7, mean by rendered breed:")
print(np.round((Y[:,:,0]-Y[:,:,7]).mean(0),3))
print("Head-weight within-quad eigenspectra")
D=np.load('/work/head_geometry.npz')['D']
for inds in [[0,3,4,7],[1,2,5,6]]:
    C=D[inds]-D[inds].mean(0)
    ev,U=np.linalg.eigh(C@C.T)
    print(inds, np.round(ev,4), '\n',np.round(U,3))
