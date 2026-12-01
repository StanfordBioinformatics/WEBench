
import pickle, numpy as np
from collections import Counter
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,vstack,hstack
from fractions import Fraction as Q
log,K,G,S=pickle.load(open('/work/algebra.pkl','rb'))
m=len(log[2]['hi'])-17
F=[]
for g in range(m):
    i=np.flatnonzero((K['A'][0]==2)&(G['A'][0]==g))[0]
    F.append(np.array(log[1]['Z']['A'][i],float)/(log[1]['zd']*S['A'][0,i]))
F=np.array(F)
P=csr_matrix(np.c_[F[:,1:],-np.eye(m)])
q=-F[:,0]
bounds=[(-1,1)]*16+[(0,None)]*m
shared=set(G['A'][1,K['A'][1]==2])&set(G['B'][1,K['B'][1]==2])
Z2=log[2]['Z']
reps={N:{int(g):i for i,g in enumerate(G[N][1]) if K[N][1,i]==2 and g not in shared} for N in "AB"}
pairs=[]
for ga,i in reps['A'].items():
    a=Z2['A'][i]
    ranks=[]
    for gb,j in reps['B'].items():
        b=Z2['B'][j]
        r=Q(a[0],b[0])
        h=a*r.denominator-b*r.numerator
        ranks.append((np.count_nonzero(h),gb,j,r,np.flatnonzero(h)))
    ranks.sort(key=lambda u:u[0])
    best=ranks[0]
    assert best[0]<=4 and best[4].min()>=17 and ranks[1][0]>best[0]
    pairs.append((ga,i,*best[1:]))
assert len(set(t[2] for t in pairs))==len(reps['B'])==len(pairs)
