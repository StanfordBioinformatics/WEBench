# WHY: Summarize saved logits and compare the predeclared candidate maps across two independent probe families.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
ids=np.array([2,5,6,7])
L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(9,13)]).reshape(16,4,8)
P=softmax(L,axis=-1)
C=softmax(L[:,:,ids],axis=-1)
print("Anatomy cat mean probabilities:\n",P.mean(0))
print("Anatomy cat within-quad probabilities:\n",C.mean(0))
print("Species mass:",P[:,:,ids].sum(-1).mean(0))
print("Mean cat logits:\n",L[:,:,ids].mean(0))
for k in range(4):
    print("Background group",k,"cat conditional:\n",C[k::4].mean(0))
maps=np.load("/work/candidate_maps.npy")
catmaps=np.unique(maps[:,ids],axis=0)
for title,M in [("original",softmax(np.load("/work/portrait_logits_16.npy"),axis=-1).mean(0)[ids]),
                 ("anatomy",P.mean(0))]:
    print(title,"fixed cat candidates:")
    v=M[np.arange(4)[None,:],catmaps].sum(1)
    for z in np.argsort(v)[-8:][::-1]:print(catmaps[z],float(v[z]))
np.save("/work/cat_anatomy_logits_16.npy",L)
