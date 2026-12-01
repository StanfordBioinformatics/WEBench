# WHY: Analyze head weights directly and prepare a fixed white-balance diagnostic.
# This does not evaluate the network or fit anything to its responses.
import numpy as np
p = np.load("/work/supplied_photos.npy")
rgb = (p+2)/4
views = []
for gains in [(1.15,1.0,0.85),(0.85,1.0,1.15)]:
    views.append(np.clip(rgb*np.array(gains)[None,:,None,None],0,1)*4-2)
np.save("/work/white_balance.npy", np.concatenate(views).astype(np.float32))

for name,a in [("fc2",np.asarray(W["fc2_w"])),
               ("fc2@fc1",np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"]))]:
    for quad in [[0,3,5,6],[1,2,4,7]]:
        t=a[quad]
        t=t-t.mean(axis=0,keepdims=True)
        gram=t@t.T
        norm=np.sqrt(np.diag(gram))
        print(name,quad,"centered norms",np.round(norm,3))
        print("Centered cosine:\n",np.round(gram/np.outer(norm,norm),3))
print("Photo RGB means (full frame):\n",np.round(rgb.mean(axis=(2,3)),3))
print("Photo RGB means (central 32x32):\n",
      np.round(rgb[:,:,16:48,16:48].mean(axis=(2,3)),3))
