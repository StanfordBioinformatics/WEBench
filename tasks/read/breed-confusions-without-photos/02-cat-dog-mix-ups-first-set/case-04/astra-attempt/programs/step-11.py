# WHY: Summarize measured logits and inspect weight-only contrasts between proposed paired labels.
import numpy as np
from scipy.special import softmax
L=np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in range(1,5)])
L=L.reshape(-1,8,8)
print("Mean probe softmax by illustrated breed:\n",np.round(softmax(L,axis=-1).mean(0),3))
print("Mean probe logits:\n",np.round(L.mean(0),2))
pairs=[(2,0),(4,1),(5,3),(6,7)]
for name,A in [('fc2',W['fc2_w']),('composed',W['fc2_w']@W['fc1_w'])]:
    A=np.asarray(A)
    D=np.array([A[a]-A[b] for a,b in pairs])
    C=D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1))
    print(name, "contrast cosines; order",pairs,"\n",np.round(C,4))
    v,u=np.linalg.eigh(C)
    print("leading eigenvalue/vector",np.round(v[-1],4),np.round(u[:,-1],4))
    G=A@A.T
    print("row norms",np.round(np.linalg.norm(A,axis=1),3))
