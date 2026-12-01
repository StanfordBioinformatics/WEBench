# WHY: Summarize measured probabilities by transformation family and inspect supplied
# image statistics and weight geometry; this does not run or fit any network.
import numpy as np, json
from scipy.special import softmax
meta = {
  1:0,2:1,3:2,4:3,5:4,6:5,7:24,8:25,9:22,10:27,11:21,12:23,
  13:26,14:28,15:6,16:11,17:33,18:34,19:35,20:36,21:38,22:39
}
json.dump(meta,open("/work/pass_metadata.json","w"),indent=2)
groups = {
 "original":[1], "pixel_shifts":list(range(7,15)),
 "crop56":list(range(2,7)), "tighter_centers":[15,16],
 "lighting":[17,18,19,20], "color":[21,22]
}
allp={}
for k in meta:
    z=np.load(f"/work/pass_{k}.npz")["source__outputs"]
    allp[k]=softmax(z,axis=-1).reshape(2,8,8).mean(axis=0)
for name,passes in groups.items():
    p=np.mean([allp[k] for k in passes],axis=0)
    print("\n",name,"top units:",p.argmax(axis=1).tolist())
    print(np.round(p,3))
    q=p[np.ix_([0,1,3,5],[0,1,3,5])]
    print("Cat-only diagnostic probabilities, renormalized:")
    print(np.round(q/q.sum(axis=1,keepdims=True),3))
x=np.load("/work/photos.npy")
print("\nRGB means:",np.round(x.mean(axis=(2,3)),3))
print("RGB standard deviations:",np.round(x.std(axis=(2,3)),3))
a=np.asarray(W["fc2_w"] @ W["fc1_w"])
for ix in [[0,1,3,5],[2,4,6,7]]:
    b=a[ix]-a[ix].mean(axis=0)
    b=b/np.linalg.norm(b,axis=1,keepdims=True)
    print("Within-quad centered weight-product cosines",ix)
    print(np.round(b@b.T,3))
chars=np.asarray(list(" .:-=+*#%@"))
lum=np.sum((x+2)/4*np.array([.299,.587,.114])[None,:,None,None],axis=1)
for j in [0,1,3,5]:
    y=lum[j].reshape(32,2,32,2).mean(axis=(1,3))
    print("\nSupplied photo",j,"luminance thumbnail")
    for row in chars[np.minimum((y*10).astype(int),9)]:
        print("".join(row))
