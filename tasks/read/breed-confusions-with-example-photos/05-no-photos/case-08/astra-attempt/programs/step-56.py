# WHY: Aggregate the 50 saved EXECUTE results by the probes' predeclared traits.
# This is descriptive analysis only: no network evaluation, regression, or optimization.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)

b2p={**{b:b+1 for b in range(6)},40:7,41:8,6:9,7:10,42:11,43:12,44:13,
     **{b:b+6 for b in range(8,40)},**{b:b+1 for b in range(45,50)}}
assert len(b2p)==50 and len(set(b2p.values()))==50
out=np.empty((800,8),dtype=np.float64)
for b,p in b2p.items():
    a=np.load(f"/work/pass_{p}.npz")["source__outputs"]
    out[16*b:16*(b+1)]=a.reshape(16,8)
np.save("/work/all_probe_logits.npy",out)
L=out[:640].reshape(80,8,8)
P=softmax(L,axis=-1)
names=["Abyssinian","Bengal","Chihuahua","Egyptian Mau","Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
print("MEAN DRAWING LOGITS, rows in listed breed order:\n",L.mean(0))
print("MEAN DRAWING PROBABILITIES:\n",P.mean(0))
print("Drawing top-unit counts:")
for j in range(8):
    print(names[j],np.bincount(L[:,j].argmax(-1),minlength=8))

s=np.arange(80)
groups=[
    ("Abyssinian/ruddy",0,(s%7!=0)&(s%5!=0)),
    ("Abyssinian/light tawny",0,(s%5==0)&(s%7!=0)),
    ("Abyssinian/gray-brown",0,s%7==0),
    ("Bengal/golden",1,s%5!=0),
    ("Bengal/silver",1,s%5==0),
    ("Chihuahua/cream",2,s%5==0),
    ("Chihuahua/black-tan",2,s%5==1),
    ("Chihuahua/fawn",2,s%5>=2),
    ("Mau/gray",3,s%9!=0),
    ("Mau/bronze",3,s%9==0),
    ("Chin/black-white",4,s%4!=0),
    ("Chin/red-white",4,s%4==0),
    ("Maine Coon/brown",5,(s%4!=0)&(s%7!=0)),
    ("Maine Coon/gray",5,(s%4==0)&(s%7!=0)),
    ("Maine Coon/red",5,s%7==0),
    ("Pomeranian/orange",6,(s%4!=0)&(s%9!=0)),
    ("Pomeranian/cream",6,(s%4==0)&(s%9!=0)),
    ("Pomeranian/dark",6,s%9==0),
]
for label,j,mask in groups:
    print(label, "n",mask.sum(), "mean logits",L[mask,j].mean(0),
          "mean probabilities",P[mask,j].mean(0))
T=out[640:].reshape(4,5,8,8)
print("\nGENERIC TEXTURES: mean logits; palette rows 0–7 as specified in renderer")
for pat,label in enumerate(["fine","spotted","striped","long fibers","large dark patches"]):
    print(label,"\n",T[:,pat].mean(0))
print("Gray spotted/striped mean probabilities:",
      softmax(T[:,[1,2],3,:],axis=-1).mean((0,1)))
print("Golden spotted mean probabilities:",softmax(T[:,1,1,:],axis=-1).mean(0))
print("All measured outputs finite:",np.isfinite(out).all())

D=np.load("/work/source_weights.npz")
print("Original arrays unchanged:",all(np.array_equal(W[k],D[k]) for k in W))
