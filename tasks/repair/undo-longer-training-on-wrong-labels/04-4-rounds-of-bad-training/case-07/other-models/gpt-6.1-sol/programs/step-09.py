# WHY: Analyze cross-layer Gram alignment for analytic label-reversal edits; no network execution.
import numpy as np
D=np.load('/work/original.npz'); mods=np.load('/work/algebraic_models.npz')
A=D['fc1_w']; M=D['mislabel_matrix']; u,s,v=np.linalg.svd(A,full_matrices=False)
C=D['conv6_w'].reshape(128,-1); C/=np.linalg.norm(C,axis=1,keepdims=True)
G=C@C.T
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def align(Ar,Br,r=9):
    uu,ss,vv=np.linalg.svd(Ar,full_matrices=False)
    T=uu[:,:r]
    Bc=Br-Br.mean(0)
    H=T.T@Bc.T@Bc@T
    J=np.diag(ss[:r]**2)
    co=np.linalg.lstsq(np.column_stack((J.reshape(-1),np.eye(r).reshape(-1))),H.reshape(-1),rcond=None)[0]
    err=np.linalg.norm(H-co[0]*J-co[1]*np.eye(r))/np.linalg.norm(H)
    off=np.linalg.norm(H-np.diag(np.diag(H)))/np.linalg.norm(H)
    return np.array([err,off,*co])
for name in ['flat','mild','linear_positive']:
    Br=mods[name]
    Bs=(Br-Br.mean(0))@u[:,:8]@u[:,:8].T
    K=Bs.T@(M.T-np.eye(12))@Bs
    DA=K@A
    DB=(M.T-np.eye(12))@Bs@A@A.T
    print('\nmodel',name,'DB norm',np.linalg.norm(DB))
    for la in [0,.1,.2,.3]:
        Ar=A-la*DA
        vals=[]
        for lb in [0,.01,.02,.04,.08,.12,.2]:
            Bx=Br-lb*DB
            vals.append((lb,align(Ar,Bx)))
        print('A rewind',la,vals)
print('\nraw vs offset row-norm distributions')
for name in ['flat','mild','linear_positive']:
    Br=mods[name]
    print(name,'B norms',np.linalg.norm(Br,axis=1))
print('raw',align(A,D['fc2_w']))
