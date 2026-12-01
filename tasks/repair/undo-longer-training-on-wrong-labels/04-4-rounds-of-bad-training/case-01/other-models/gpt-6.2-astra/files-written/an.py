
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
