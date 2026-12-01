# WHY: Build algebraic kernel operators for the proposed compression; no image or network activation is computed.
from pathlib import Path
code = r'''
import numpy as np

def corr(x,y,ell=1.25,nugget=.15):
    x=np.asarray(x); y=np.asarray(y)
    return np.exp(-((x[:,None]-y[None,:])/ell)**2/2)+nugget*(x[:,None]==y[None,:])

def projection(src,ell=1.25,pooled=False):
    src=np.asarray(src)
    if pooled:
        dst=np.arange(-2,4)
        Q=np.zeros((6,3))
        for j in range(3):Q[2*j:2*j+2,j]=.5
    else:
        dst=np.arange(-1,2); Q=np.eye(3)
    G=Q.T@corr(dst,dst,ell)@Q
    H=Q.T@corr(dst,src,ell)
    P=np.linalg.solve(G,H)
    v=np.linalg.solve(G,np.ones(3)); v/=v.sum()
    P+=v[:,None]*(1-P.sum(axis=0))[None,:]
    return P,G

def project2(K,ys,xs,ell=1.25,pooled=False):
    Py,Gy=projection(ys,ell,pooled)
    Px,Gx=projection(xs,ell,pooled)
    B=np.einsum('ah,oihw,bw->oiab',Py,K,Px,optimize=True)
    G=np.kron(Gy,Gx)
    G/=np.diag(G).mean()
    return B,G

def boundary_dc(a,n,s=1,d=1):
    kh,kw=a.shape[-2:]; p=np.arange((n+s-1)//s)*s
    fy=np.array([np.mean((p+(i-kh//2)*d>=0)&(p+(i-kh//2)*d<n)) for i in range(kh)])
    fx=np.array([np.mean((p+(i-kw//2)*d>=0)&(p+(i-kw//2)*d<n)) for i in range(kw)])
    return np.einsum('oihw,h,w->oi',a,fy,fx)

def full_residual(W):
    R=np.zeros((96,96,3,3))
    for g in range(4):
        R[g*24:(g+1)*24,g*24:(g+1)*24]=W['conv4_w'][g*24:(g+1)*24]
    R[np.arange(96),np.arange(96),1,1]+=1
    return R

def aggregate(K,labels,k):
    if labels is None:return K.copy()
    E=np.eye(k)[labels]
    return np.einsum('oihw,ij->ojhw',K,E,optimize=True)

def metric_features(K,G,beta=None):
    L=np.linalg.cholesky(G)
    F=(K.reshape(K.shape[0],K.shape[1],9)@L).reshape(K.shape[0],-1)
    if beta is not None:F=np.column_stack([F,beta])
    return F

def make_operators():
    W=np.load('/work/source_weights.npz')
    C=np.load('/work/design_centers.npz')
    c=[C['rgb'],C['c1'],C['c2'],C['c3'],C['c5'],C['c6']]
    K=[]; G=[]; B=[]
    A,M=project2(W['conv1_w'],np.arange(-1,2),np.arange(-2,3),pooled=True)
    K.append(A/c[1][:,None,None,None]); G.append(M)
    B.append((boundary_dc(W['conv1_w'],64,2)@c[0]+W['conv1_b'])/c[1])
    A,M=project2(W['conv2_w'],np.arange(-2,3),np.arange(-1,2))
    K.append(A*c[1][None,:,None,None]/c[2][:,None,None,None]); G.append(M)
    B.append((boundary_dc(W['conv2_w'],32,2)@c[1]+W['conv2_b'])/c[2])
    A,M=project2(W['conv3_w'],np.arange(-1,2)*2,np.arange(-1,2)*2)
    # Fixed positive-homogeneous scaling for the omitted 2x2 max pool.
    K.append(2*A*c[2][None,:,None,None]/c[3][:,None,None,None]); G.append(M)
    B.append(2*(boundary_dc(W['conv3_w'],16,1,2)@c[2]+W['conv3_b'])/c[3])
    R=full_residual(W)*C['residual_gate'][:,None,None,None]
    F=np.zeros((128,96,3,9))
    for t in range(7):
        F[:,:,:,t:t+3]+=np.einsum('oj,jihw->oihw',W['conv5_w'][:,:,0,t],R,optimize=True)
    # Algebraic composition with average pooling: a 6x18 coefficient tensor.
    F=np.repeat(np.repeat(F,2,axis=2),2,axis=3)/4
    A,M=project2(F,np.arange(-2,4),np.arange(-8,10),ell=1.5)
    K.append(A*c[3][None,:,None,None]/c[4][:,None,None,None]); G.append(M)
    B.append((boundary_dc(W['conv5_w'],8)@C['c4']+W['conv5_b'])/c[4])
    A,M=project2(W['conv6_w'],np.arange(-3,4),[0])
    K.append(A*c[4][None,:,None,None]/c[5][:,None,None,None]); G.append(M)
    B.append((boundary_dc(W['conv6_w'],8)@c[4]+W['conv6_b'])/c[5])
    H=W['fc1_w']*c[5][None,:]
    f2=W['fc2_w']-W['fc2_w'].mean(axis=0,keepdims=True)
    imp=[None]*5
    imp[4]=((f2*f2).sum(axis=0)[:,None]*H*H).sum(axis=0)
    imp[4]/=imp[4].mean()
    for l in range(3,-1,-1):
        a=K[l+1].reshape(K[l+1].shape[0],K[l+1].shape[1],9)
        en=np.einsum('ois,st,oit->oi',a,G[l+1],a,optimize=True)
        imp[l]=np.einsum('o,oi->i',imp[l+1],en)
        imp[l]/=imp[l].mean()
    out={'H':H,'rgb':c[0]}
    for l in range(5):
        out[f'K{l}']=K[l];out[f'G{l}']=G[l];out[f'B{l}']=B[l]
        out[f'I{l}']=np.clip(imp[l],.05,20)
    np.savez('/work/operators.npz',**out)
    for l in range(5):
        print('operator',l,K[l].shape,'coefficient norm',np.linalg.norm(K[l]),
              'centering residual norm',np.linalg.norm(B[l]),
              'importance range', (imp[l].min(),imp[l].max()))
'''
Path('/work/weight_design.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from weight_design import make_operators
make_operators()
