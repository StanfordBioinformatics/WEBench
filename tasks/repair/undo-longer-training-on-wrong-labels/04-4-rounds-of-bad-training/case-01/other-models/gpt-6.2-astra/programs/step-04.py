# WHY: Measure head group contrast geometry and alignment to trunk channel weights by weight products.
import numpy as np
from pathlib import Path
p=Path('/work/an.py')
p.write_text('''
import numpy as np
from scipy import linalg as la,stats
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A,a,B,b=[W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']]
C=W['conv6_w'].reshape(128,-1); D=W['conv6_w'].sum((2,3)); q=W['attn_q']
I=np.eye(128); one=np.ones(128); Z=I-one[:,None]*one/128
cat=np.array([0,5,7,10]); bul=np.array([11,1,2,6]); una=np.array([3,4,8,9]); groups=[cat,bul,una]
rn=lambda X: X/np.linalg.norm(X,axis=1,keepdims=True).clip(1e-10)
ac=A@Z
U,S,Vh=la.svd(ac,full_matrices=False)
cu,cs,cr=la.svd(C,full_matrices=False)
Dnorm=rn(D)
Cn=rn(C)
''')
exec(p.read_text())
for M in [A, C, Cn, Dnorm]:
 M= M if M is A else M.T
 z=rn(M.T)
 print('cos-distribution ',np.percentile((z@z.T-np.eye(128)).ravel(),[0,5,25,50,75,95,100]))
for P,n in [(B,"B"),(B@Z@A@Z,"centered BA"),(B@Z@A@Z@Cn,"centered BACn")]:
 print(n)
 for gr in groups:
  print('group',gr)
  Q=P[gr]; Q=Q-Q.mean(1,keepdims=True)
  R=Q-Q.mean(0)
  print("norms", la.norm(Q,axis=1),"cos pairs",np.round((rn(Q)@rn(Q).T)[np.triu_indices(4,1)],2))
  print("proj along group mean, contr-rel-group", np.round(Q@rn(Q.mean(0)[None])[0],2),np.round(la.norm(R,axis=1),2))
print("row B best and worst for channel projections")
T=B@Z@ac@Cn@Cn.T
for j in range(12):
 inds=T[j].argsort()
 print(j, inds[-10:],np.round(T[j,inds[-10:]],1),np.bincount(T.argmax(0),minlength=12)[j])
print("B stats & correlations in deciles of row means A")
for idx in np.array_split(A.mean(1).argsort(),6):
 print(len(idx),round(A[idx].mean(),4),B[:,idx].mean(1))
