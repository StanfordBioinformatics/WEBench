# WHY: Inspect supplied weights and class-row geometry; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
names = ["Bengal","Birman","Bombay","British Shorthair","Egyptian Mau","Ragdoll","American Bulldog","American Pit Bull Terrier","Basset Hound","Beagle","English Cocker Spaniel","English Setter","Havanese","Keeshond","Leonberger","Miniature Pinscher","Newfoundland","Pomeranian","Pug","Yorkshire Terrier"]
w=np.array(W['fc2_w']); b=np.array(W['fc2_b'])
v=w-w.mean(0)
print("redirect",W['redirect'])
print("output bias",b)
print("row norms",np.linalg.norm(w,axis=1))
print("centered row norms",np.linalg.norm(v,axis=1))
print("column common norm",np.linalg.norm(w.mean(0)))
cos=v@v.T/np.outer(np.linalg.norm(v,axis=1),np.linalg.norm(v,axis=1))
print("centered cosines\n",np.round(cos,3))
for s,t in np.asarray(W["redirect"],int):
    print(names[s],"=>",names[t],"cos",cos[s,t],"norms",np.linalg.norm(v[[s,t]],axis=1))
f=np.array(W["fc1_w"]); fb=np.array(W["fc1_b"])
print("fc1 singular values",np.linalg.svd(f,compute_uv=False))
print("fc1 bias range",fb.min(),fb.max(),"mean",fb.mean(),"std",fb.std())
print("fc2 entry min max",w.min(),w.max(),"fc1 entry min max",f.min(),f.max())
np.savez("/work/source_weights.npz",**{k:np.array(v) for k,v in W.items()})
