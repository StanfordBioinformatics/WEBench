# WHY: Compare several predefined, weight-only class-alignment statistics without evaluating inputs.
import numpy as np
w=np.load('/work/source_weights.npz')
maps=np.load('/work/maps.npz')
A=maps['C4']; F=maps['F']
B=w['conv4_b']
K=np.zeros((9,96,96))
for g in range(4):
    K[:,24*g:24*g+24,24*g:24*g+24]=w['conv4_w'][24*g:24*g+24].reshape(24,24,9).transpose(2,0,1)
C5=w['conv5_w'].sum((2,3)); C6=w['conv6_w'].sum((2,3))
def normalize_rows(M):
    return M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12)
def cc(M): return M-M.mean(0,keepdims=True)
def pos(M): return np.maximum(M,0)
def scores(D,A=A):
    N=normalize_rows(D)
    V=N@A
    return np.stack([(N*V).sum(1),
                     (N*normalize_rows(V)).sum(1),
                     np.linalg.norm(N@(A+np.eye(96)),axis=1),
                     N@B,
                     (N*(N@K[4])).sum(1),
                     (N*(N@(A-K[4]))).sum(1)],1)
methods={}
methods['signed']=maps['D4']
methods['normrows']=F@normalize_rows(w['fc1_w'])@normalize_rows(C6)@normalize_rows(C5)
methods['classpositive']=cc(pos(w['fc2_w'])@w['fc1_w']@C6@C5)
methods['guided']=cc(pos(pos(pos(F)@w['fc1_w'])@C6)@C5)
methods['guidednorm']=cc(pos(pos(pos(F)@normalize_rows(w['fc1_w']))@normalize_rows(C6))@normalize_rows(C5))
methods['signedpos']=cc(pos(maps['D4']))
methods['guidedpos']=cc(pos(methods['guided']))
for name,D in methods.items():
    s=scores(D)
    print('\n',name,'[quadratic,cosine,residual norm,bias,center,offcenter]')
    print(np.round(s,3))
    print('lowest quadratic',np.argsort(s[:,0])[:6])
    print('lowest cosine',np.argsort(s[:,1])[:6])
print('\nspatial signed quadratic (rows classes, cols 3x3 taps):')
D=normalize_rows(maps['D4'])
print(np.round(np.array([(D*(D@k)).sum(1) for k in K]).T,3))
print('\nper-channel conv4 weight norms, sum, bias')
print(np.round(np.stack([np.linalg.norm(w['conv4_w'].reshape(96,-1),axis=1),
                         A.sum(1),B],1),3))
np.savez('/work/directions.npz',**methods)
