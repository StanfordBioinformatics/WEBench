# WHY: Whiten and residualize weight-derived class directions, then inspect their filter alignments.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.asarray(W['fc2_w']); A-=A.mean(0)
B=np.asarray(W['fc1_w'])
D=A@B
vals,U=np.linalg.eigh(D@D.T)
print("head Gram eigenvalues",vals)
P=np.eye(128)
Ks={i:np.asarray(W[f'conv{i}_w']).sum((2,3)) for i in range(1,7)}
M4=np.zeros((96,96))
for g in range(4): M4[g*24:(g+1)*24,g*24:(g+1)*24]=Ks[4][g*24:(g+1)*24]
M4+=2*np.eye(96)
for l in [6,5,4,3,2]: P=P@(M4 if l==4 else Ks[l])
desc=np.load('/work/path_summaries.npz')['desc']
for power in [0,0.25,0.5,0.75,1]:
    ev=np.zeros_like(vals)
    ev[vals>1e-8]=np.maximum(vals[vals>1e-8],.15)**(-power)
    R=(U*ev)@U.T
    C=R@D@P
    C/=np.linalg.norm(C)
    print('whitening power',power,'RGB texture descriptors\n',C@desc)
    print('class-direction gram\n',(R@D)@(R@D).T)
print('pair residuals')
for i,j in [(0,4),(4,0),(1,6),(6,1),(2,5),(5,2),(3,7),(7,3)]:
    c=(D[i]-(D[i]@D[j])/(D[j]@D[j])*D[j])@P
    c/=np.linalg.norm(c)
    print(i,'minus',j,'desc',c@desc,'top',np.argsort(c)[-8:][::-1],'bottom',np.argsort(c)[:8])
