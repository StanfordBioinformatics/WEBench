# WHY: Summarize EXECUTE observations and paired breed contrasts; this does not fit a model or modify the fixed candidates.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
batch_for_pass=[0,1,2,3,32,33,34,16,17,18,19]
L=[]; meta=[]
for p,b in enumerate(batch_for_pass,1):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1:print("Saved result keys:",z.files)
    a=z[z.files[0]].reshape(2,8,8)
    L.append(a)
    meta.extend([b*2,b*2+1])
L=np.concatenate(L,axis=0); meta=np.array(meta)
np.savez("/work/observations_11.npz",logits=L,variants=meta)
print("Mean softmax by illustrated breed:")
print(softmax(L,axis=2).mean(axis=0))
print("Mean logits:")
print(L.mean(axis=0))
print("Argmax frequencies:")
print(np.stack([(L.argmax(axis=2)==u).mean(axis=0) for u in range(8)],axis=1))
for a,b in [(0,3),(5,6)]:
    D=(L[:,a,a]-L[:,a,b])-(L[:,b,a]-L[:,b,b])
    print("Paired contrast for",a,b,"(positive favors own orientation):",
          "mean",D.mean(),"range",D.min(),D.max(),"positive fraction",np.mean(D>0))
for f in range(3):
    A=L[meta//32==f]
    print("Composition family",f,"n",len(A),"mean softmax:\n",softmax(A,axis=2).mean(axis=0))
