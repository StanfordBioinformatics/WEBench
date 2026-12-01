# WHY: Summarize EXECUTE outputs directly; no fitting, optimization, or new network evaluation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
for j in range(8):
    f=np.load(f"/work/pass_{j+1}.npz")
    if j==0: print("saved keys",f.files)
    a=f[f.files[0]]
    a=np.asarray(a).reshape(16,8)
    quad=[0,1,3,7] if j in [0,1,3,7] else [2,4,5,6]
    print("breed",j)
    print("mean probabilities",softmax(a,axis=1).mean(0))
    print("within-quad probabilities",quad,softmax(a[:,quad],axis=1).mean(0))
    print("mean logits",a.mean(0))
    if j in [2,5,6]:
        print("cat contrasts 2-4,4-6,6-5 by palette")
        for k in range(4):
            z=a[k::4].mean(0)
            print(k,np.round([z[2]-z[4],z[4]-z[6],z[6]-z[5]],3))
