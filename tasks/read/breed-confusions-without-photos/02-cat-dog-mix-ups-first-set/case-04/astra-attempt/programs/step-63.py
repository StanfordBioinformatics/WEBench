# WHY: Consolidate completed measurements and verify weight integrity; no further network execution or fitting.
import numpy as np
from scipy.special import softmax
main_passes=list(range(1,25))+list(range(35,51))
L=np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in main_passes]).reshape(80,8,8)
P=softmax(L,axis=-1)
print("80 fixed breed illustrations each, mean probabilities:\n",np.round(P.mean(0),4))
print("Mean logits:\n",np.round(L.mean(0),3))
for s in range(5):
    Z=L[16*s:16*(s+1)]
    print("group",s,"Persian mean probabilities at units 1,4:",
          np.round(softmax(Z,axis=-1).mean(0)[4,[1,4]],4))
    print("group",s,"Bulldog/Birman mean (unit 2 minus unit 0):",
          np.round((Z[:,:,2]-Z[:,:,0]).mean(0)[[0,2]],4))
np.save('/work/probes/main_logits.npy',L)
old=np.load('/work/weights_copy.npz')
unchanged={k:np.array_equal(np.asarray(W[k]),old[k]) for k in W}
print("Every supplied array unchanged:",all(unchanged.values()))
print("Illustrative probes only; no natural photographs were tested.")
