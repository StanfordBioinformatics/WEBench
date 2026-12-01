# WHY: Compare within-group weight contrasts and directional offsets under a fixed convolution-derived metric.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55;br=B+D[4][1]/1.55
F=W['conv6_w'].reshape(128,-1);F/=np.linalg.norm(F,axis=1,keepdims=True)
r=np.clip(F@F.T,-1,1)
C=.9*(np.sqrt(np.maximum(0,1-r*r))+(np.pi-np.arccos(r))*r-1)/(np.pi-1)+.1*np.eye(128)
ev,V=np.linalg.eigh(C);L=(V*np.sqrt(np.maximum(ev,1e-12)))@V.T
LL=np.zeros((129,129));LL[:128,:128]=L;LL[-1,-1]=1
def comp(a,c):
    na=np.linalg.norm(a,axis=1);nc=np.linalg.norm(c,axis=1)
    rs=na[:,None]*nc[None,:];r=np.clip(a@c.T/rs,-1,1)
    p=np.clip(a[:,-1]/na,-1,1)[:,None];q=np.clip(c[:,-1]/nc,-1,1)[None,:]
    rt=lambda z:np.sqrt(np.maximum(0,1-z*z))
    k=rs*(r/4+(r*(np.arcsin(r)+np.arcsin(p)+np.arcsin(q))+rt(r)+q*rt(p)+p*rt(q))/(2*np.pi))
    ma=(na+a[:,-1])/np.sqrt(2*np.pi);mc=(nc+c[:,-1])/np.sqrt(2*np.pi)
    return k-np.outer(ma,mc),ma,mc
for dj in [0,4]:
    v=np.linalg.svd(D[dj][0],full_matrices=False)[2][0]
    if v[:-1].mean()<0:v=-v
    transform=lambda a:np.column_stack([a@LL,8*(a@v)])
    ref=transform(ar);kr,mr,_=comp(ref,ref)
    print("\nDIRECTION",dj)
    for j in [0,2,3,4,6,7,8,9]:
        a=transform(A+D[j][0]);b=B+D[j][1]
        k,m,_=comp(a,a);kc,_,_=comp(a,ref)
        print("candidate",j)
        for ids in [[0,1,3,4],[2,7,8,10],[5,6,9,11]]:
            p=np.eye(4)-np.ones((4,4))/4
            y=p@b[ids,:-1];yr=p@br[ids,:-1]
            vv=y@k@y.T;vr=yr@kr@yr.T;cross=y@kc@yr.T
            co=np.trace(cross)/np.sqrt(np.trace(vv)*np.trace(vr))
            coord=p@(b[ids,:-1]@m+b[ids,-1]-br[ids,:-1]@mr-br[ids,-1])
            den=np.sqrt(np.maximum(np.diag(vr),1e-20))
            print(ids,"centered-cos",round(co,3),"relative coordinate",np.round(coord/den,2))
