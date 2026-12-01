# WHY: Summarize the completed, fixed-probe EXECUTE measurements without fitting any model or generator.
import numpy as np
from scipy.special import softmax
def read(i):
    return np.load(f"/work/pass_{i}.npz")["source__outputs"]
P=np.stack([read(i) for i in list(range(1,9))+list(range(33,51))])
C=np.stack([read(i) for i in range(17,33)])
T=np.stack([read(i) for i in range(9,17)])
names=["Basset Hound","Beagle","Bengal","Bombay","British Shorthair","Chihuahua","Egyptian Mau","German Shorthaired Pointer","Great Pyrenees","Persian","Pomeranian","Pug","Ragdoll","Russian Blue","Shiba Inu","Siamese"]
print("Counts:",len(P)*16,"portraits,",len(C)*16,"coat/silhouettes,",len(T)*16,"controls")
print("j: portrait own wins /26; coat/silhouette own wins /16; best own margin; common portrait replacement")
for j,n in enumerate(names):
    own=np.concatenate([P[:,j,:],C[:,j,:]])
    margins=own[:,j]-np.max(np.delete(own,j,axis=1),axis=1)
    pc=np.bincount(P[:,j,:].argmax(1),minlength=16)
    alt=pc.copy();alt[j]=0
    print(j,n,int(pc[j]),int(np.sum(C[:,j,:].argmax(1)==j)),
          round(margins.max(),3),names[int(alt.argmax())],int(alt.max()))
np.savez("/work/all_measurements.npz",portraits=P,coats=C,textures=T)
# Confirm that the supplied weight arrays have not been changed.
saved=np.load("/work/weights.npz")
print("All supplied arrays identical to initial copies:",all(np.array_equal(W[k],saved[k]) for k in W))
