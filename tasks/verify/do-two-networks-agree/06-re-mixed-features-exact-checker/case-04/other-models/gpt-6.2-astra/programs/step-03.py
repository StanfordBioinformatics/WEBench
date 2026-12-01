# WHY: Build exact global affine representations, certify stable units with interval bounds, group proportional rows, and compare the output forms.
code = r'''
import numpy as np
from fractions import Fraction as Q
from math import gcd
import pickle

names='AB'
def iden(a):
    return max(float(v).as_integer_ratio()[1] for v in np.unique(a))
def intmat(a,d):
    return (a*d).astype(np.int64).astype(object)

h={n:np.eye(16,17,1,dtype=int).astype(object) for n in names}
den=1
low=np.array([1]+[-1]*16,dtype=object)
high=np.array([1]+[1]*16,dtype=object)
# Variable labels include layer and group for g, and layer 0 for the inputs.
labels=[(-1,0)]+[(0,i) for i in range(16)]
reps={}
intervals={}
ans={}
for n in names:
    ans[n.lower()+'_kind']=np.zeros((3,256))
    ans[n.lower()+'_group']=np.zeros((3,256))
    ans[n.lower()+'_scale']=np.ones((3,256))
for l in range(1,5):
    dl=max(iden(W[f"{n}_{t}{l}"]) for n in names for t in "Wb")
    zz={}
    for n in names:
        Z=intmat(W[f"{n}_W{l}"],dl)@h[n]
        Z[:,0]+=intmat(W[f"{n}_b{l}"],dl)*den
        zz[n]=Z
    den*=dl
    if l==4:
        break
    groups={}
    grow=[]
    ulo=[]
    for n in names:
        Z=zz[n]
        L=np.maximum(Z,0)@low + np.minimum(Z,0)@high
        U=np.maximum(Z,0)@high + np.minimum(Z,0)@low
        for i,row in enumerate(Z):
            if U[i]<=0:
                k=0
            elif L[i]>=0:
                k=1
            else:
                k=2
                g=gcd(*row)
                v=tuple(int(x)//g for x in row)
                if v not in groups:
                    groups[v]=len(groups)
                    grow.append(v)
                    ulo.append(int(U[i])//g)
                    assert U[i]%g==0
                j=groups[v]
                s=Q(g,den)
                assert Q(float(s))==s and 1e-12<=float(s)<=1e12
                ans[n.lower()+'_scale'][l-1,i]=float(s)
                ans[n.lower()+'_group'][l-1,i]=j
            ans[n.lower()+'_kind'][l-1,i]=k
        print('layer',l,'net',n,'kind counts',np.bincount(ans[n.lower()+'_kind'][l-1].astype(int),minlength=3))
    cnt=len(groups)
    dim=len(labels)
    for n in names:
        h[n]=np.zeros((256,dim+cnt),dtype=object)
        for i in range(256):
            k=ans[n.lower()+'_kind'][l-1,i]
            if k==1:
                h[n][i,:dim]=zz[n][i]
            elif k==2:
                j=int(ans[n.lower()+'_group'][l-1,i])
                h[n][i,dim+j]=gcd(*zz[n][i])
    print('new groups',cnt,'common denominator',den)
    for j,v in enumerate(grow):
        reps[(l,j)]={key:int(a) for key,a in zip(labels,v) if a}
        intervals[(l,j)]=(0,ulo[j])
    labels.extend((l,j) for j in range(cnt))
    low=np.r_[low,np.zeros(cnt,dtype=object)]
    high=np.r_[high,np.array(ulo,dtype=object)]
diff={key:Q(v,den) for key,v in zip(labels,zz['A'][0]-zz['B'][0]) if v}
print('output A-B nonzero terms',len(diff))
print(list(diff.items())[:60])
pickle.dump((reps,intervals,diff),open('/work/analysis.pkl','wb'))
np.savez('/work/cert.npz',**ans)
if not diff:
    np.savez('/work/answer.npz',verdict=np.ones(1),x=np.zeros(16),**ans)
'''
open('/work/certify.py','w').write(code)
exec(code)
