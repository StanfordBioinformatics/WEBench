# WHY: Summarize saved EXECUTE logits and inspect coarse photo luminance;
# neither operation evaluates a network or fits a predictor.
import numpy as np

def probabilities(pass_id):
    z = np.load(f"/work/pass_{pass_id}.npz")["source__outputs"].astype(np.float64)
    e = np.exp(z-z.max(-1,keepdims=True))
    return e/e.sum(-1,keepdims=True)

for name, ids in [("original+flip",[1]), ("56 crops",range(2,7)),
                  ("48 crops",range(7,12)), ("40 crops",range(12,17))]:
    p = np.stack([probabilities(i).reshape(2,8,8) for i in ids])
    avg = p.mean(axis=(0,1))
    print(name)
    print(np.round(avg,3))
    print("Top units:", avg.argmax(1).tolist())

photos = np.load("/work/photos.npy")
chars = np.array(list(" .,:;irsXA253hMHGS#9B&@"))
for j in [0,1,3,5,6,7]:
    pix = photos[j]/4+0.5
    gray = (pix*np.array([0.299,0.587,0.114])[:,None,None]).sum(0)
    gray = gray.reshape(32,2,32,2).mean((1,3))
    print("\nPhoto",j,"luminance (dark=space, light=@)")
    for row in chars[np.minimum((gray*(len(chars)-1)).astype(int),len(chars)-1)]:
        print("".join(row))
