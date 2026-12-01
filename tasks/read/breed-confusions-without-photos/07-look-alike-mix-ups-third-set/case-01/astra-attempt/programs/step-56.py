# WHY: Record direct summaries of the fixed audit and weight similarities; no fitting or network evaluation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
ranges={0:range(25,27),1:range(27,29),2:range(29,33),3:range(33,35),
        4:range(35,39),5:range(39,43),6:range(43,47),7:range(47,49)}
for j, ps in ranges.items():
    a=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in ps])
    q=[0,1,3,7] if j in [0,1,3,7] else [2,4,5,6]
    print("audit breed",j,"mean probabilities",softmax(a,axis=1).mean(0))
    print("quad probabilities",softmax(a[:,q],axis=1).mean(0))
    if j in [0,1,3,7]:
        print("pair contrasts 0-1,3-7",np.mean(a[:,0]-a[:,1]),np.mean(a[:,3]-a[:,7]))
    else:
        print("4-6 contrast by batch",
              [round(float(np.mean(a[p*16:(p+1)*16,4]-a[p*16:(p+1)*16,6])),3)
               for p in range(len(a)//16)])
H=W["fc2_w"]@W["fc1_w"]
cos=H@H.T/np.outer(np.linalg.norm(H,axis=1),np.linalg.norm(H,axis=1))
print("Cat head-product cosine; order 2,4,5,6\n",cos[np.ix_([2,4,5,6],[2,4,5,6])])
print("All original weights unchanged:",
      all(np.array_equal(W[k],np.load("/work/source_weights.npz")[k]) for k in W))
