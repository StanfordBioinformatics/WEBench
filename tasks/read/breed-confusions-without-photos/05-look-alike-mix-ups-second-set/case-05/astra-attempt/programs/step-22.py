# WHY: Apply predefined image-domain transformations and summarize existing EXECUTE results.
# Transformations use no network outputs; the summary performs no fitting.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import softmax
L=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,17)])
L=L.reshape(16,8,2,8).transpose(1,0,2,3).reshape(8,32,8)
print("Mean softmax, first 32 portraits per breed:\n",np.round(softmax(L,axis=-1).mean(1),3))
for j in range(8):
    q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
    print(j,"quad probabilities",q,np.round(softmax(L[j][:,q],axis=-1).mean(0),3))
print("Dog contrast logits 1-7 by breed:",np.round((L[:,:,1]-L[:,:,7]).mean(1),3))
print("Cat contrast logits 0-3 by breed:",np.round((L[:,:,0]-L[:,:,3]).mean(1),3))
for kind in range(3):
    for batch in range(4):
        A=np.load(f"/work/portraits_{batch:02d}.npy")
        out=[]
        for i,x in enumerate(A):
            im=x.transpose(1,2,0)*.25+.5
            if kind in [0,2]:
                im=zoom(im[7:51,10:54],(64/44,64/44,1),order=1)
            if kind in [1,2]:
                r=np.random.default_rng(909091+batch*31+i)
                n=r.normal(size=(64,64))
                fine=gaussian_filter(n,(.60,1.8))
                fine=fine/(fine.std()+1e-9)
                fine2=gaussian_filter(r.normal(size=(64,64)),(.9,.6))
                fine2=fine2/(fine2.std()+1e-9)
                coarse=gaussian_filter(r.normal(size=(64,64)),3)
                coarse=coarse/(coarse.std()+1e-9)
                amplitude=.025+.04*im.mean(-1)
                texture=amplitude*(.65*fine+.35*fine2)+.017*coarse
                im=np.clip(im+texture[...,None],0,1)
            out.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
        np.save(f"/work/augmented_{4*kind+batch:02d}.npy",np.stack(out))
np.save("/work/portrait_logits_first16.npy",L)
print("Saved 12 fixed augmentation batches.")
