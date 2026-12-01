# WHY: Inspect co-positive classifier weights and summarize completed measurements without fitting any model or answer to them.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]-W["fc2_w"].mean(0)
for mode,A in [("fc2",F),("fc2_fc1",F@W["fc1_w"])]:
    count=np.zeros((8,8)); strength=np.zeros((8,8))
    for v in A.T:
        ids=np.argsort(v)[::-1];i,j=ids[:2]
        count[i,j]+=1;count[j,i]+=1
        q=max(0,v[j]-v[ids[2]])
        strength[i,j]+=q;strength[j,i]+=q
    print(mode,"top-two counts\n",count)
    print(mode,"top-two separation strengths\n",strength)
    P=np.maximum(A,0)
    C=P@P.T
    print(mode,"positive-only cosine\n",C/np.sqrt(np.outer(np.diag(C),np.diag(C))))
z=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(16,8) for p in range(13,21)])
a=z.reshape(8,8,2,8).transpose(1,0,2,3).reshape(8,16,8)
np.save("/work/second_measured_logits.npy",a)
print("Second design mean softmax\n",softmax(a,axis=-1).mean(1))
print("Second design mean logits\n",a.mean(1))
print("Basset vs Beagle mean (logit3-logit0)",(a[[1,2],:,3]-a[[1,2],:,0]).mean(1))
for j,groups in [(0,{"ruddy/sorrel":[i for i in range(16) if i not in [10,15]],"blue/fawn":[10,15]}),
                 (5,{"dark":[0,2,4,5,8,10,12,13],"gold/brown":[1,3,6,7,9,11,14,15]}),
                 (7,{"brown tabby":[0,1,2,6,7,8,9,10,14,15],"red":[3,11],"silver":[4,12],"black":[5,13]})]:
    for name,ids in groups.items():
        print("breed",j,name,"mean probability",softmax(a[j,ids],axis=-1).mean(0))
