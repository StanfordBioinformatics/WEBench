# WHY: Form weight products and compare their geometry; these are not network activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W['fc2_w']); A=A-A.mean(0)
B=np.asarray(W['fc1_w'])
def cos(X):
    return (X@X.T)/np.maximum(np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)),1e-15)
D=A@B
print('fc2@fc1 cosine\n',cos(D))
print('fc2@fc1 norms',np.linalg.norm(D,axis=1))
print('fc1 rows: sum range',np.percentile(B.sum(1),[0,10,25,50,75,90,100]))
print('fc1 row norms range',np.percentile(np.linalg.norm(B,axis=1),[0,10,25,50,75,90,100]))
for u in range(8):
    idx=np.argsort(D[u])[-12:][::-1]
    print('unit',u,'top conv6 channel directions',idx,'values',D[u,idx])
K={i:np.asarray(W[f'conv{i}_w']).sum((2,3)) for i in range(1,7)}
K4=np.zeros((96,96))
for g in range(4): K4[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
K4+=np.eye(96)
for mode in ['signed','positive','centered']:
    C=D.copy()
    for l in [6,5,4,3,2]:
        M=K4 if l==4 else K[l]
        if mode=='positive': C=np.maximum(C,0)@np.maximum(M,0)
        elif mode=='centered': C=C@(M-M.mean(0,keepdims=True))
        else: C=C@M
        C-=C.mean(0,keepdims=True)
        C/=max(np.linalg.norm(C),1e-15)
        if l in [6,5,3,2]:
            print(mode,'to conv',l-1,'cos\n',cos(C))
    print(mode,'RGB sum product\n',C@K[1])
    print(mode,'conv1 directions\n',C)
np.savez('/work/head_geometry.npz',D=D)
