# WHY: Match symbolic layer-2 rows up to sparse coefficient changes and use global LPs to test joint reachability of each change.
from pathlib import Path
p=Path('/work/pairs.py')
p.write_text('''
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
''')
exec(p.read_text())
# t <= normalized z and t <= normalized affine argument of the differing hinge.
joint=[]
Pu=hstack((P,csr_matrix((m,1))),format='csr')
obj=np.zeros(16+m+1); obj[-1]=-1
for ga,i,gb,j,r,nz in pairs:
    for N,h in [('A',i),('B',j)]:
        row=Z2[N][h]
        z=np.array(row[1:],float)/float(row[0])
        for col in nz:
            g1=col-17
            fj=F[g1]/float(log[2]['hi'][col])
            M=vstack((Pu,csr_matrix(np.r_[-z,1.][None,:]),csr_matrix(np.r_[-fj[1:],np.zeros(m),1.][None,:])),format='csr')
            lp=linprog(obj,A_ub=M,b_ub=np.r_[q,1.,fj[0]],bounds=bounds+[(None,None)],method='highs')
            assert lp.success
            joint.append((ga,gb,N,h,g1,-lp.fun,lp.x[:16]))
nvals=[x[5] for x in joint]
print("tests",len(joint),"min and max joint positivity margins",min(nvals),max(nvals))
active=[x for x in joint if x[5]>1e-7]
print("positive joint margins",len(active),"distinct A groups",len(set(t[0] for t in active)))
print("largest margins for coactivations; tuple (gA,gB,net,row,g1,margin)")
for t in sorted(active,key=lambda t:-t[5])[:15]: print(t[:-1])
with open('/work/joint.pkl','wb') as f: pickle.dump(joint,f)
