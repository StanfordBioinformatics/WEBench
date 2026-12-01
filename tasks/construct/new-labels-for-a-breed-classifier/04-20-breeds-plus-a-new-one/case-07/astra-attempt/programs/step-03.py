# WHY: Compare two stated semantic weight constructions using only norms and inner products of supplied weights.
import numpy as np
z=np.load("/work/source_weights.npz")
w,b=z["fc2_w"],z["fc2_b"]
names=["Abyssinian","Birman","Bombay","EgyptianMau","Ragdoll","RussianBlue","AmBulldog","PitBull","Boxer","Havanese","JapaneseChin","Keeshond","Leonberger","MinPinscher","Newfoundland","Pomeranian","Pug","Samoyed","StaffBull","Yorkshire"]
c=w-w.mean(axis=0)
blend=np.zeros(20)
blend[[9,10,6,17]]=[.4,.2,.2,.2]
contrasted=blend.copy()
contrasted[3]+=.15
contrasted[5]-=.15
contrasted[12]+=.15
contrasted[15]-=.15
target_norm=np.median(np.linalg.norm(c[6:],axis=1))
print("Target centered norm (median dog row):",float(target_norm))
for name,coef in [("blend",blend),("contrasted_blend",contrasted)]:
    direction=coef@c
    gain=target_norm/np.linalg.norm(direction)
    effective=np.full(20,(1-gain)/20)+gain*coef
    row=effective@w
    bias=effective@b
    cosine=(c@direction)/(np.linalg.norm(c,axis=1)*np.linalg.norm(direction))
    print("\n",name)
    print("raw centered norm",float(np.linalg.norm(direction)),"gain",float(gain))
    print("centered sum",float((row-w.mean(0)).sum()),"bias",float(bias))
    print("weight range",float(row.min()),float(row.max()))
    print("closest rows",[(names[i],round(float(cosine[i]),4)) for i in np.argsort(-cosine)[:10]])
    print("coefficients",dict((names[i],round(float(v),5)) for i,v in enumerate(effective)))
np.savez("/work/head_designs.npz",blend=blend,contrasted_blend=contrasted,target_norm=np.float64(target_norm))
