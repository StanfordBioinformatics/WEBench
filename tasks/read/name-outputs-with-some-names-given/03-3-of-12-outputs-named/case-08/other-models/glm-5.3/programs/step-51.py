# WHY: Build score[u,j] = mean z-scored response of unit u over all probes designed for breed j
# (z-score across units within each probe, so no probe dominates by magnitude). Then run the
# Hungarian algorithm and compare with my hypothesis:
# u0=Birman, u1=Pom, u2=Wheaten, u3=Ragdoll, u4=Siamese, u5=GSP, u6=Staffy, u7=Shiba,
# u8=Leo, u9=BSH, u10=Mau, u11=RBlue.
import numpy as np
from scipy.optimize import linear_sum_assignment
def get(f):
    d=np.load(f); k=[v for v in d.files if 'output' in v][0]; return d[k]
P={i:get('/work/pass_%d.npz'%i) for i in range(1,18)}

# probe index sets per breed (file, row)
PROBES={
 'birman': [(7,0),(7,1),(7,2),(7,3),(11,0),(13,0),(3,1)],
 'ragdoll':[(7,4),(7,5),(7,6),(7,7),(11,1),(13,1),(3,2)],
 'siamese':[(7,8),(7,9),(7,10),(7,11),(11,2),(13,2),(3,0)],
 'gsp':    [(7,12),(7,13),(7,14),(7,15),(11,3),(13,3),(3,12),(3,13),(9,13)],
 'leo':    [(15,0),(15,1),(15,2),(15,3),(15,9),(15,10),(15,12),(11,4),(13,4),(3,10),(9,14),(6,0),(6,1),(6,9),(6,11)],
 'staffy': [(15,4),(15,5),(15,6),(15,7),(15,8),(15,11),(15,13),(11,5),(13,5),(3,11),(9,15),(6,4),(6,5),(6,13)],
 'pom':    [(16,0),(16,1),(16,2),(16,3),(16,4),(17,0),(17,1),(17,2),(17,3),(11,6),(13,6),(3,7),(8,4),(8,6),(9,0),(9,2),(9,3),(5,15)],
 'shiba':  [(11,7),(13,7),(3,8),(9,4),(9,5),(9,6),(8,1),(8,2),(8,3),(8,11),(8,14),(5,0),(5,1),(5,12)],
 'wheaten':[(16,5),(16,6),(16,7),(16,8),(16,9),(17,4),(17,5),(17,6),(17,7),(17,8),(17,9),(11,8),(13,8),(3,9),(9,8),(9,9),(9,10),(5,8),(5,9),(5,14)],
 'bsh':    [(16,10),(16,11),(16,12),(4,0),(4,1),(4,2),(4,3),(10,0),(10,1),(10,2),(10,3),(11,9),(13,9),(3,3)],
 'rblue':  [(16,13),(16,14),(16,15),(4,4),(4,5),(4,6),(4,7),(10,4),(10,5),(10,6),(10,7),(11,10),(13,10),(3,4)],
 'mau':    [(10,8),(10,9),(10,10),(10,11),(4,8),(4,9),(4,10),(4,11),(11,11),(13,11),(3,5),(3,6)],
}
breeds=['birman','bsh','mau','gsp','leo','pom','ragdoll','rblue','shiba','siamese','staffy','wheaten']
# listed-breed index j: 0 Birman,1 BSH,2 Mau,3 GSP,4 Leo,5 Pom,6 Ragdoll,7 RBlue,8 Shiba,9 Siamese,10 Staffy,11 Wheaten
jdx={'birman':0,'bsh':1,'mau':2,'gsp':3,'leo':4,'pom':5,'ragdoll':6,'rblue':7,'shiba':8,'siamese':9,'staffy':10,'wheaten':11}

# z-score each probe across units
Z={}
for i in P:
    R=P[i]
    m=R.mean(1,keepdims=True); s=R.std(1,keepdims=True)+1e-9
    Z[i]=(R-m)/s

S=np.zeros((12,12))
cnt=np.zeros(12)
for b,pl in PROBES.items():
    j=jdx[b]
    acc=[]
    for (f,r) in pl:
        acc.append(Z[f][r])
    acc=np.array(acc)
    S[:,j]=acc.mean(0)
    cnt[j]=len(acc)
print("probe counts per breed:", {b:int(cnt[jdx[b]]) for b in PROBES})
np.set_printoptions(precision=2, suppress=True)
print("\nS[u,j] (rows=units, cols=listed breeds 0..11):")
print("      "+"".join(f"  j{j:02d} " for j in range(12)))
for u in range(12):
    print(f"u{u:02d}  "+" ".join(f"{S[u,j]:+.2f}" for j in range(12)))

r,c=linear_sum_assignment(-S)
print("\nHungarian matching (unit -> breed j):")
tot=0
for u,j in zip(r,c): print(f"  u{u} -> j{j} ({breeds[j]})  score={S[u,j]:+.3f}"); tot+=S[u,j]
print("total:",tot)
hyp={0:0,1:5,2:11,3:6,4:9,5:3,6:10,7:8,8:4,9:1,10:2,11:7}
match=all(hyp[u]==j for u,j in zip(r,c))
print("\nmatches my hypothesis:", match)
# check uniqueness: second-best matching total
print("\nrow-wise argmax per unit:")
for u in range(12):
    j=np.argmax(S[u]); print(f"  u{u}: argmax j{j} ({breeds[j]}) val={S[u,j]:+.2f}")
