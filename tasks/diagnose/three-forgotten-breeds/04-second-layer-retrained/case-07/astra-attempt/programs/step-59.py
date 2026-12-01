# WHY: Compute descriptive counts and logit margins from the completed EXECUTE results, without fitting or further network evaluation.
import numpy as np
def load(n):
    return np.load(f"/work/pass_{n}.npz")["source__outputs"]
P=np.stack([load(n) for n in list(range(1,8))+list(range(12,29))])
T=np.stack([load(n) for n in range(29,37)])
C=np.stack([load(n) for n in range(8,12)])
S=np.stack([load(n) for n in range(37,51)])
names=["Birman","Boxer","British Shorthair","Chihuahua","Egyptian Mau","English Cocker Spaniel",
       "English Setter","Great Pyrenees","Havanese","Leonberger","Miniature Pinscher","Pug",
       "Samoyed","Scottish Terrier","Sphynx","Wheaten Terrier"]
for name,A in [("portraits",P),("profiles",S),("textures",T),("noise",C)]:
    flat=A.reshape(-1,16)
    print(name,"n",len(flat),"argmax counts",np.bincount(flat.argmax(1),minlength=16))
    print("maximum class margin",np.round([
        (flat[:,j]-np.max(np.delete(flat,j,axis=1),axis=1)).max() for j in range(16)],3))
B=np.concatenate([P,S],axis=0)
flat=B.reshape(-1,16)
print("\nAnimal-shaped probes: class, total wins/608, intended wins/38, mean intended margin, max intended margin, common alternative")
for j in range(16):
    a=B[:,j]
    other=a.copy(); other[:,j]=-np.inf
    margin=a[:,j]-other.max(1)
    alt=np.bincount(other.argmax(1),minlength=16)
    print(j,names[j],int((flat.argmax(1)==j).sum()),int((margin>0).sum()),
          *np.round([margin.mean(),margin.max()],3), int(alt.argmax()))
print("\nPortrait confusion counts (rows intended breed, columns output):")
conf=np.zeros((16,16),int)
for v in range(24):
    for j in range(16): conf[j,P[v,j].argmax()]+=1
print(conf)
np.savez("/work/diagnostic_summary.npz",portraits=P,profiles=S,textures=T,noise=C,portrait_confusion=conf)
