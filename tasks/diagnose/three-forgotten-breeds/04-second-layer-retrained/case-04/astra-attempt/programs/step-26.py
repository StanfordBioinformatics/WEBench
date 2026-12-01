# WHY: Aggregate the fixed-probe EXECUTE measurements and quantify each unit's response deficit.
import numpy as np
from scipy.special import softmax
a=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(-1,16) for p in range(1,20)])
m=a.copy()
for j in range(16): m[:,j]=a[:,j]-np.max(np.delete(a,j,axis=1),axis=1)
prob=softmax(a,axis=1)
names=["Abyssinian","American Bulldog","Beagle","Bengal","Birman","Bombay","Egyptian Mau",
"English Cocker Spaniel","German Shorthaired Pointer","Havanese","Maine Coon","Persian","Pug",
"Ragdoll","Samoyed","Scottish Terrier"]
print("unit breed: wins, max margin, max probability, mean top-5 probabilities")
for j,n in enumerate(names):
    print(j,n,int((a.argmax(1)==j).sum()),round(float(m[:,j].max()),3),
          round(float(prob[:,j].max()),3),round(float(np.sort(prob[:,j])[-5:].mean()),3))
print("Units with no wins:",np.flatnonzero(np.bincount(a.argmax(1),minlength=16)==0))
np.savez("/work/summary_19.npz",logits=a,margins=m,probabilities=prob)
