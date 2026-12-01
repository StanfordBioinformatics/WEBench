# WHY: Measure norms and spectra of weight-to-weight products; these do not evaluate the network on inputs.
import numpy as np
w=np.load('/work/original.npz')
A=w['fc1_w']; C=w['fc2_w']
don=[0,3,6,7,8,10]; rec=[1,2]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
P=np.eye(128)-np.ones((128,128))/128
for offset in [0,.02,.03]:
    D=C.copy(); D[don]+=offset; D[rec]-=offset
    D-=D.mean(0)
    prod=D@A
    print('\noffset',offset)
    print('row norms C',np.linalg.norm(D,axis=1))
    print('row norms C A',np.linalg.norm(prod,axis=1))
    print('row means C A',prod.mean(1))
    print('row norms C A centred-input',np.linalg.norm(prod@P,axis=1))
    print('alignment ratios centred-input',np.linalg.norm(prod@P,axis=1)/np.linalg.norm(D,axis=1))
    print('A Gram per output direction',np.diag(D@A@P@A.T@D.T))
T=np.zeros((2,12))
T[0,[0,3,6]]=-1/3; T[0,1]=1
T[1,[7,8,10]]=-1/3; T[1,2]=1
print('\nKnown contrast singular values',np.linalg.svd(T@C@A,compute_uv=False))
print('Known contrast products: input means/std', (T@C@A).mean(1),(T@C@A).std(1))
print('Pairwise output/input-alignment correlation')
B=C-C.mean(0)
K=B@B.T
H=B@A@P@A.T@B.T
print('K\n',K)
print('H\n',H)
