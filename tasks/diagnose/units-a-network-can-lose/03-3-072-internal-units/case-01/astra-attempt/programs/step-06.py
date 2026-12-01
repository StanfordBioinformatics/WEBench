# WHY: Compare weight rows and columns to uncover sparse departures from proportionality and masked cancellations.
import numpy as np, pickle
from collections import Counter
with open('/work/reduced.pkl','rb') as f: s=pickle.load(f)
R=np.column_stack([W['W2'],W['b2']])
# Exclude biases for finding densely shared incoming weights.
V=W['W2']; norm=np.linalg.norm(V,axis=1)
cos=(V@V.T)/(norm[:,None]*norm[None,:])
np.fill_diagonal(cos,0)
near=[]
for j in range(1536):
    k=int(np.argmax(abs(cos[j])))
    if j<k and abs(cos[j,k])>.95:
        ratios=V[j,V[k]!=0]/V[k,V[k]!=0]
        ratio,count=Counter(ratios).most_common(1)[0]
        delta=R[j]-ratio*R[k]
        ids=np.flatnonzero(delta)
        near.append((j,k,ratio,ids.tolist(),delta[ids].tolist()))
print('row near proportional count',len(near))
for z in near: print(z)
print('top absolute row cos',sorted([(float(abs(cos[j]).max()),j,int(abs(cos[j]).argmax())) for j in range(1536)],reverse=True)[:45])
for j in [6,619,649]:
    inds=np.argsort(abs(cos[j]))[-5:][::-1]
    print('pair affected row',j,'W3',W['W3'][0,j],'closest rows',[(int(k),float(cos[j,k]),W['W3'][0,k]) for k in inds])
# Small deviations between first-layer outgoing column pairs, allowing their incoming proportionality scale.
print('column norm percentiles',np.percentile(np.linalg.norm(V,axis=0),[0,1,10,50,90,99,100]))
cv=V.T
cn=np.linalg.norm(cv,axis=1)
cc=(cv@cv.T)/(cn[:,None]*cn[None,:]); np.fill_diagonal(cc,0)
cnear=[]
for i in range(1536):
    k=int(np.argmax(abs(cc[i])))
    if i<k and abs(cc[i,k])>.95:
        ratios=cv[i,cv[k]!=0]/cv[k,cv[k]!=0]
        ratio,count=Counter(ratios).most_common(1)[0]
        delta=cv[i]-ratio*cv[k]; ids=np.flatnonzero(delta)
        cnear.append((i,k,ratio,ids.tolist(),delta[ids].tolist(),s['unit_group'][i],s['unit_group'][k],s['unit_sign'][i],s['unit_sign'][k]))
print('column near proportional count',len(cnear))
for z in cnear: print(z)
s.update(near=near,cnear=cnear)
with open('/work/reduced.pkl','wb') as f: pickle.dump(s,f)
