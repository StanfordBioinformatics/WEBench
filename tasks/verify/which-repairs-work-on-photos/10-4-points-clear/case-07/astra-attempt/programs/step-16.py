# WHY: Build an alternative weight-space metric from convolution-filter inner products and compare head geometry.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55;br=B+D[4][1]/1.55
F=W['conv6_w'].reshape(128,-1)
F=F/np.linalg.norm(F,axis=1,keepdims=True)
r=np.clip(F@F.T,-1,1)
C=(np.sqrt(np.maximum(0,1-r*r))+(np.pi-np.arccos(r))*r-1)/(np.pi-1)
C=.9*C+.1*np.eye(128)
ev,V=np.linalg.eigh(C)
L=(V*np.sqrt(np.maximum(ev,1e-12)))@V.T
LL=np.zeros((129,129));LL[:128,:128]=L;LL[-1,-1]=1
print("conv6 angular correlation eigenvalues",ev[-15:])
P=np.eye(12)-np.ones((12,12))/12
def comp(a,c):
    na=np.linalg.norm(a,axis=1); nc=np.linalg.norm(c,axis=1)
    rs=na[:,None]*nc[None,:]
    r=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    p=np.clip(a[:,-1]/na,-1,1)[:,None];q=np.clip(c[:,-1]/nc,-1,1)[None,:]
    rt=lambda z:np.sqrt(np.maximum(0,1-z*z))
    k=rs*(r/4+(r*(np.arcsin(r)+np.arcsin(p)+np.arcsin(q))+rt(r)+q*rt(p)+p*rt(q))/(2*np.pi))
    ma=(na+a[:,-1])/np.sqrt(2*np.pi);mc=(nc+c[:,-1])/np.sqrt(2*np.pi)
    return k-np.outer(ma,mc),ma,mc
for dj in [0,4]:
    v=np.linalg.svd(D[dj][0],full_matrices=False)[2][0]
    if v[:-1].mean()<0:v=-v
    for scale in [4,8,12]:
        def transform(a):return np.column_stack([a@LL,scale*(a@v)])
        ref=transform(ar);kr,mr,_=comp(ref,ref)
        yr=P@br[:,:-1];vr=yr@kr@yr.T;cr=P@(br[:,:-1]@mr+br[:,-1])
        den=np.sqrt(np.maximum(np.diag(vr),1e-20))
        print("\nconv6 metric, direction",dj,"scale",scale)
        for j,(d,e) in enumerate(D):
            a=transform(A+d);b=B+e
            k,m,_=comp(a,a);kc,_,_=comp(a,ref)
            y=P@b[:,:-1];vv=y@k@y.T;cross=y@kc@yr.T
            co=np.trace(cross)/np.sqrt(np.trace(vv)*np.trace(vr))
            error=(P@(b[:,:-1]@m+b[:,-1])-cr)/den
            print(j,round(co,3),round(np.sqrt(np.mean(error**2)),3),round(np.max(np.abs(error)),3))
