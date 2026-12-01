# WHY: Compare spatially weighted filter geometry with downstream weight geometry; no inputs or activations are used.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import combinations
z=np.load("/work/source_weights.npz"); A=z["W1"];B=z["W2"];C=z["W3"]-z["W3"].mean(axis=0,keepdims=True)
bads=list(combinations(range(12),3))
goodsets=np.array([[j for j in range(12) if j not in b] for b in bads])
ii,jj=np.triu_indices(9,1)
left=goodsets[:,ii];right=goodsets[:,jj]
Hs={}
for alpha in [1,2,4]:
    D=(C@(np.maximum(B,0)+alpha*np.minimum(B,0))).T
    H=D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1))
    h=H[left,right];h-=h.mean(axis=1,keepdims=True);h/=np.linalg.norm(h,axis=1,keepdims=True)
    Hs[alpha]=h
yy,xx=np.indices((28,28))
records=[];target_index=bads.index((0,5,6));best_known=[]
for sy in [0,1,2,4]:
 for sx in [0,1,2,3,5,8]:
  for radius in [5,8,12,1000]:
   mask=np.exp(-((yy-13.5)**2+(xx-13.5)**2)/(2*radius**2))
   X0=gaussian_filter(A.reshape(12,28,28),(0,sy,sx))*mask
   for reflect in [False,True]:
    X=(X0+X0[:,:,::-1])/2 if reflect else X0
    for centered in [False,True]:
     F=X.reshape(12,-1).copy()
     if centered:F-=F.mean(axis=1,keepdims=True)
     G=F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
     g=G[left,right];g-=g.mean(axis=1,keepdims=True);g/=np.linalg.norm(g,axis=1,keepdims=True)
     for alpha,h in Hs.items():
      corr=(g*h).sum(axis=1)
      t=int(corr.argmax())
      rec=(float(corr[t]),bads[t],sy,sx,radius,reflect,centered,alpha)
      records.append(rec)
      best_known.append((float(corr[target_index]),(0,5,6),sy,sx,radius,reflect,centered,alpha))
records.sort(reverse=True);best_known.sort(reverse=True)
print("Highest joint correlations:")
for r in records[:30]:print(r)
print("Highest correlations conditional on 0,5,6:")
for r in best_known[:20]:print(r)
from collections import Counter
print("Winning fault-set frequencies",Counter(r[1] for r in records).most_common(15))
import pickle
with open("/work/spatial_geometry_search.pkl","wb") as f:pickle.dump(dict(records=records,known=best_known),f)
