# WHY: Compare all permitted mappings using head-weight components orthogonal
# to frozen-trunk structure, and inspect parameter energies to assess that projection.
import numpy as np
from itertools import product
from scipy.optimize import nnls
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
c=np.asarray(W["conv6_w"]).reshape(128,-1)
q,s,_=np.linalg.svd(c,full_matrices=False)
one=np.ones(128)
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
energy=np.sum((u@q)**2,axis=0)
print("Direction index, conv6 squared singular value, fc1 energy, constant-direction loading:")
for i in list(range(20))+[24,32,48,64,80,96,112,127]:
    print(i,np.round([s[i]**2,energy[i],(q[:,i]@one)**2],5))
coef,_=nnls(np.column_stack([np.ones(128),s*s]),energy)
print("Nonnegative weight-energy fit, intercept and slope:",coef)
print("Implied ridge:",coef[0]/coef[1] if coef[1]>0 else None)
directions={}
for k in [8,10,12,16,24]:
    directions["remove "+str(k)]=one-q[:,:k]@(q[:,:k].T@one)
for ridge in [.05,.1,.2,.4]:
    directions["ridge "+str(ridge)]=q@((q.T@one)/(s*s+ridge))
if coef[1]>0:
    directions["energy-based ridge"]=q@((q.T@one)/(s*s+coef[0]/coef[1]))
for name,r in directions.items():
    y=u@r/(one@r)
    full=np.linalg.lstsq(np.column_stack([np.ones(128),v.T]),y,rcond=None)[0]
    print("\n",name,"full class coefficients:",np.round(full[1:],4))
    scores=[]
    for states in product(*[[-1]+G for G in groups]):
        if states==(-1,-1,-1): continue
        d=np.zeros(12)
        for G,t in zip(groups,states):
            if t!=-1:
                d[G]=-1
                d[t]=3
        z=d@v
        scores.append((float(np.corrcoef(z,y)[0,1]),states))
    print("top 6:",[(states,round(sc,4)) for sc,states in sorted(scores,reverse=True)[:6]])
