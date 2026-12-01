# WHY: Derive exact cross-network pairings and discrepancy equations for strengthening a global MILP.
import numpy as np,pickle
from fractions import Fraction
from collections import Counter
d=pickle.load(open("/work/symbolic.pkl","rb"))
pairs=pickle.load(open("/work/aligned2.pkl","rb"))
offset2=17+len(d["metadata"][0])
maps={}
for i,j,r,delta in pairs:
    ga=int(d["groups"]["A"][1,i]); gb=int(d["groups"]["B"][1,j])
    sa=Fraction(float(d["scales"]["A"][1,i]));sb=Fraction(float(d["scales"]["B"][1,j]))
    alpha=r*sb/sa
    if gb in maps: assert maps[gb]==(ga,alpha)
    maps[gb]=(ga,alpha)
print("layer2 mapping",len(maps),"nontrivial",sum(a!=b or r!=1 for b,(a,r) in maps.items()))
Z=d["records"][2]["Z"]
Za=np.array(Z["A"],object)
Zb=np.array(Z["B"],object)
for gb,(ga,alpha) in maps.items():
    if gb!=ga:
        Zb[:,offset2+ga]+=Zb[:,offset2+gb]/alpha
        Zb[:,offset2+gb]=0
ia=np.where(d["kinds"]["A"][2]==2)[0]
ib=np.where(d["kinds"]["B"][2]==2)[0]
a=np.array(Za[ia],float);b=np.array(Zb[ib],float)
sim=(a/np.linalg.norm(a,axis=1)[:,None])@(b/np.linalg.norm(b,axis=1)[:,None]).T
pairs3=[]
sizes=Counter()
for k,i in enumerate(ia):
    j=ib[sim[k].argmax()]
    p=np.argmax(abs(np.array(Zb[j],float)))
    r=Fraction(Za[i,p])/Fraction(Zb[j,p])
    delta=[(q,Fraction(v)-r*Fraction(w)) for q,(v,w) in enumerate(zip(Za[i],Zb[j])) if Fraction(v)!=r*Fraction(w)]
    sizes[len(delta)]+=1
    ga=int(d["groups"]["A"][2,i]);gb=int(d["groups"]["B"][2,j])
    sa=Fraction(float(d["scales"]["A"][2,i]));sb=Fraction(float(d["scales"]["B"][2,j]))
    pairs3.append((ga,gb,r*sb/sa))
print("layer3 after layer2 identification: residual sizes",sizes)
print("distinct paired layer3 groups",len(set(pairs3)))
assert sizes.get(0,0)==len(pairs3)
data={"map2":maps,"pairs3":sorted(set(pairs3)),"offset2":offset2}
with open("/work/pairing.pkl","wb") as f:pickle.dump(data,f)
