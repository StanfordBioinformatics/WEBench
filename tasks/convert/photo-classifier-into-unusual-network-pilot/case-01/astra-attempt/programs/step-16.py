# WHY: Replace the approximate second rectifier with exact padded-zero rectification
# and shifted-mean cancellation. Channel duplication is selected from weights only.
import numpy as np
import shutil
S=np.load("/work/source_weights.npz")
Z=np.load("/work/answer.npz")
A=np.load("/work/conversion_analysis.npz")
T={k:Z[k].copy() for k in Z.files}
shutil.copyfile("/work/answer.npz","/work/pool_fused_smooth_candidate.npz")
d=S["head"][:,1]-S["head"][:,0]
db=float(S["bias"][1]-S["bias"][0])
Z2=A["Z2"]; ts=A["transport_scale"]
influence=abs(d)*np.linalg.norm(S["w2"].reshape(12,-1),axis=1)
positive=np.flatnonzero(d>0)
negative=np.flatnonzero(d<0)
dup_pos=int(positive[np.argmax(influence[positive])])
dup_neg=int(negative[np.argmax(influence[negative])])
duplicated=[dup_pos,dup_neg]

# Linearize the last snake; its argument is bounded by 1e-8 over the input domain.
e8=1e-8/max(Z2)
T["w8"][:]=0;T["b8"][:]=0
for i in range(12):
    T["w8"][i,i,1,1]=e8/ts[i]
T["b8"][12]=np.pi
vbound=Z2+e8*Z2**2  # |sin(t)^2| <= t^2

# Fourteen main maps. Alternating shifts are fixed geometrically, not selected from behavior.
sources=list(range(12))+duplicated
shifts=[-1 if i%2==0 else 1 for i in range(12)]
coeff=d.copy()
for i in duplicated:
    coeff[i]*=.5
coeff=list(coeff)
for i in duplicated:
    shifts.append(-shifts[i])
    coeff.append(float(d[i]/2))
coeff=np.array(coeff)

group_coeff={s:np.zeros(12) for s in [-1,1]}
for i,s,c in zip(sources,shifts,coeff):
    group_coeff[s][i]+=c
Bshift={s:float(np.dot(abs(group_coeff[s]),vbound)+1) for s in [-1,1]}
e9=1e-12/(1+max(vbound)+max(Bshift.values())+
          max(np.dot(abs(group_coeff[s]),vbound) for s in [-1,1]))

T["w9"][:]=0;T["b9"][:]=0;T["w10"][:]=0
for j,(i,s,c) in enumerate(zip(sources,shifts,coeff)):
    T["w9"][j,i,1+s,1]=e9/e8
    T["w10"][j]=np.array([-c,c])/(2*e9)
for j,s in enumerate([-1,1],start=14):
    T["w9"][j,:12,1+s,1]=e9*group_coeff[s]/e8
    T["w9"][j,12,1+s,1]=-e9*Bshift[s]/np.pi
    T["w10"][j]=np.array([1.,-1.])/(2*e9)
# Each shift retains 12 of the 16 spatial locations.
score_bias=db+.75*sum(Bshift.values())
T["b10"][:]=[-score_bias/2,score_bias/2]

np.savez("/work/answer.npz",**T)
np.savez("/work/final_head_analysis.npz",
         sources=np.array(sources),shifts=np.array(shifts),coefficients=coeff,
         duplicated=np.array(duplicated),influence=influence,
         e8=e8,e9=e9,vbound=vbound,
         negative_shift_bound=Bshift[-1],positive_shift_bound=Bshift[1],
         score_bias=score_bias)
print("duplicated source channels",duplicated)
print("weight influences",influence)
print("main-map source channels",sources)
print("main-map shifts",shifts)
print("sum of duplicated coefficients equals original head:",
      max(abs(np.bincount(sources,weights=coeff,minlength=12)-d)))
print("auxiliary negativity margins",
      [Bshift[s]-np.dot(abs(group_coeff[s]),vbound) for s in [-1,1]])
print("last-snake argument bound",e8*max(Z2))
print("all finite float64",all(t.dtype==np.float64 and np.isfinite(t).all() for t in T.values()))
