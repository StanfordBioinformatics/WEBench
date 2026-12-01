# WHY: Compare output directions using weight products, including linearized channel paths; no input or activation is evaluated.
import numpy as np
D=np.load('/work/weights_copy.npz')
F=D['fc2_w']
A=D['fc1_w']
def describe(name,X):
    X=X-X.mean(axis=0,keepdims=True)
    c=X@X.T
    c/=np.sqrt(np.outer(np.diag(c),np.diag(c)))
    print(name, '\n',np.round(c,2))
    vals,vec=np.linalg.eigh(X@X.T)
    print('top components',np.round(vec[:,-3:]*np.sqrt(vals[-3:]),3))
describe('centered head',F)
P=F@A
describe('fc2 @ fc1',P)
for l in [6,5,4,3,2,1]:
    K=D[f'conv{l}_w'].sum(axis=(2,3))
    if l==4:
        B=np.eye(96)
        for g in range(4):
            B[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24]
        K=B
    P=P@K
    describe(f'linear weight paths through conv{l}',P)
    if l==1: print('RGB path coefficients',np.round(P,4))
