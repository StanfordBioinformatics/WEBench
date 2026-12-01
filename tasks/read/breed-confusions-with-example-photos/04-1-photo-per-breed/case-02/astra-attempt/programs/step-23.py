# WHY: Summarize saved EXECUTE logits and inspect low-resolution supplied images;
# no network evaluation or parameter/answer fitting is performed.
import numpy as np
from scipy.special import softmax

z = np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"].reshape(2,8,8)
                    for i in range(2,21)],axis=0)
for name, a in [("Full-frame shifts",z[:16]),("60-pixel crops",z[16:26]),
                ("56-pixel crops",z[26:36]),("48-pixel centers",z[36:38])]:
    q=softmax(a,axis=-1).mean(axis=0)
    print(name, "argmax", q.argmax(axis=1))
    print(np.round(q,3))
np.save("/work/logits_so_far.npy", z)

p=np.load("/work/supplied_photos.npy")
chars=np.array(list(" .,:;irsXA253hMHGS#9B&@"))
for j in [0,2,3,5,6]:
    grey=np.tensordot(np.array([.299,.587,.114]),(p[j]+2)/4,axes=(0,0))
    grey=grey.reshape(32,2,64).mean(axis=1)
    quant=np.clip((grey*(len(chars)-1)).astype(int),0,len(chars)-1)
    print(f"\nPHOTO {j} grayscale:")
    for row in quant:
        print("".join(chars[row]))
