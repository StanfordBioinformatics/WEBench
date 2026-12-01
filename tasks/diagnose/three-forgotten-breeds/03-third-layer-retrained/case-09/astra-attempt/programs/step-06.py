# WHY: Build spatial weight adjoints and test the stability of the weight-only diagnosis.
import numpy as np, itertools
w=np.load('/work/weights.npz')
F=w['fc2_w']-w['fc2_w'].mean(0)
K4=np.zeros((96,96,3,3))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24]
def adjoint(D,K):
    # Transpose of a kernel's linear map applied to class-derived weight directions.
    n,co,h,ww=D.shape; ci=K.shape[1]; kh,kw=K.shape[2:]
    R=np.zeros((n,ci,h,ww))
    for y in range(kh):
        dy=y-kh//2
        oy=slice(max(0,-dy),min(h,h-dy))
        iy=slice(max(0,dy),min(h,h+dy))
        for x in range(kw):
            dx=x-kw//2
            ox=slice(max(0,-dx),min(ww,ww-dx))
            ix=slice(max(0,dx),min(ww,ww+dx))
            R[:,:,iy,ix]+=np.einsum('nohw,oi->nihw',D[:,:,oy,ox],K[:,:,y,x],optimize=True)
    return R
paths={}
for start in ['uniform','center','four']:
    pattern=np.zeros((8,8))
    if start=='uniform':pattern[:]=1/64
    elif start=='center':pattern[3,3]=1
    else:pattern[2,2]=pattern[2,5]=pattern[5,2]=pattern[5,5]=.25
    for leak in [0,.1,.3]:
        def clip(x):return np.maximum(x,0)+leak*np.minimum(x,0)
        D=clip(F@w['fc1_w'])[:,:,None,None]*pattern
        D=clip(adjoint(D,w['conv6_w']))
        D=clip(adjoint(D,w['conv5_w']))
        E=adjoint(D,K4)
        for rg in [.25,.5,1.]:
            U=clip(D+rg*E).sum((2,3))
            U/=np.linalg.norm(U,axis=1,keepdims=True)
            paths[f'{start}_{leak}_{rg}']=U
np.savez('/work/spatialpaths.npz',**paths)
C=w['conv3_w'].sum((2,3)); b=w['conv3_b']
scale=np.linalg.norm(w['conv2_w'].reshape(64,-1),axis=1)
print('conv2 norm range',scale.min(),scale.max())
triples=list(itertools.combinations(range(16),3))
counts=np.zeros(16)
for key,D0 in paths.items():
    common=D0.mean(0)
    D=D0-common
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    bests=[]
    for power in [0,.5,1.]:
        m=scale**power; m/=m.mean()
        t=-.4*C@m-b
        B=np.stack([np.ones(96),common],1)
        Q=np.linalg.qr(B)[0]
        t-=Q@(Q.T@t)
        X=D.T-Q@(Q.T@D.T)
        X/=np.linalg.norm(X,axis=0,keepdims=True)
        out=[]
        for tri in triples:
            A=X[:,tri]
            coef=np.linalg.solve(A.T@A+.1*np.eye(3),A.T@t)
            if coef.min()<0:continue
            r=t-A@coef
            out.append((float((r@r+.1*coef@coef)/(t@t)),tri))
        out.sort()
        bests.append((power,out[:2]))
        counts[list(out[0][1])]+=1
    print(key,bests)
print('best triple frequencies (81 variants):',counts)
