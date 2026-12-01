# WHY: Compare known fault contrasts with unaffected within-group contrasts using only head-weight geometry.
import numpy as np
from scipy.linalg import null_space
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; b=z['fc1_b']; B=z['fc2_w']; c=z['fc2_b']
groups=[[1,2,11,5],[0,3,8,7],[4,6,9,10]]
K=[5,7,10]; S=[0,1,2,3,4,6,8,9,11]
m=A.mean(1); e=np.ones(128)/np.sqrt(128)
Bc=B-B.mean(0)
np.set_printoptions(precision=5,linewidth=180,suppress=True)
print("row-centered fc2 Gram:")
Br=B-B.mean(1,keepdims=True)
print(Br@Br.T)
C=[]; G=[]; D=[]
for gr in groups:
    g=np.zeros(12); g[gr]=.25; G.append(g)
    t=np.zeros(12); t[gr[-1]]=1; t[gr[:-1]]=-1/3; C.append(t)
    for v in [[1,-1,0],[1,1,-2]]:
        q=np.zeros(12);q[gr[:-1]]=v;q/=np.linalg.norm(q);D.append(q)
C=np.array(C);G=np.array(G);D=np.array(D)
T=C/np.linalg.norm(C,axis=1)[:,None]
for n,Q in [('target contrasts',T),('absent contrasts',D),('group averages',G)]:
    F=Q@B
    print(n)
    print("norms",np.linalg.norm(F,axis=1))
    print("means",F.mean(1))
    print("rowcentered norms",np.linalg.norm(F-F.mean(1,keepdims=True),axis=1))
    print("correlation with fc1 means",[np.corrcoef(f,m)[0,1] for f in F])
    print("A projection norms",np.linalg.norm(F@A,axis=1))
    print("centered A projection norms",np.linalg.norm(F@(A-m[:,None]),axis=1))
    print("bias",Q@c)
F=T@B; H=D@B
print("target contrast Gram, input-constant removed:\n",F@F.T-np.outer(F@e,F@e))
print("absent contrast Gram, input-constant removed:\n",H@H.T-np.outer(H@e,H@e))
print("target vs absent geometry:\n",F@H.T)
print("group Gram:\n",G@Br@Br.T@G.T)
print("target contrasts vs group means:\n",T@Br@Br.T@G.T)
print("B neuron means vs A rowmean simple bins:")
for lo,hi in zip([-1,-.02,-.01,0,.01,.02,.03],[-.02,-.01,0,.01,.02,.03,1]):
    ix=(m>=lo)&(m<hi)
    print(lo,hi,int(ix.sum()), "B absent/target/all",B[S][:,ix].mean(),B[K][:,ix].mean(),B[:,ix].mean(),
          "A row std",A[ix].std(1).mean())
print("A bias regression slope on rowmean",np.cov(m,b,bias=True)[0,1]/np.var(m))
print("bias residual std",np.std(b-m*np.cov(m,b,bias=True)[0,1]/np.var(m)))
