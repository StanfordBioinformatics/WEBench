# WHY: Decompose a weight-space angular embedding into common-direction and centered components.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55;br=B+D[4][1]/1.55
v=np.linalg.svd(D[4][0],full_matrices=False)[2][0]
if v[:-1].mean()<0:v=-v
P=np.eye(12)-np.ones((12,12))/12
def components(a,c):
    na=np.linalg.norm(a,axis=1); nc=np.linalg.norm(c,axis=1)
    rs=na[:,None]*nc[None,:]
    r=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    p=np.clip(a@v/na,-1,1)[:,None];q=np.clip(c@v/nc,-1,1)[None,:]
    root=lambda z:np.sqrt(np.maximum(0,1-z*z))
    k=rs*(r/4+(r*(np.arcsin(r)+np.arcsin(p)+np.arcsin(q))+root(r)+q*root(p)+p*root(q))/(2*np.pi))
    ma=(na+a@v)/np.sqrt(2*np.pi);mc=(nc+c@v)/np.sqrt(2*np.pi)
    return k-np.outer(ma,mc),ma,mc
for scale in [4,8,12,16]:
    ref=ar+(scale-1)*np.outer(ar@v,v)
    kr,mr,_=components(ref,ref)
    yr=P@br[:,:-1]
    vr=yr@kr@yr.T
    coord_ref=P@(br[:,:-1]@mr+br[:,-1])
    denom=np.sqrt(np.maximum(np.diag(vr),1e-20))
    print("\nSCALE",scale,"reference coordinate",coord_ref,"reference centered norms",denom)
    for j,(d,e) in enumerate(D):
        a=A+d;b=B+e
        a=a+(scale-1)*np.outer(a@v,v)
        k,m,_=components(a,a);kc,_,_=components(a,ref)
        y=P@b[:,:-1]
        vv=y@k@y.T;cross=y@kc@yr.T
        co=np.trace(cross)/np.sqrt(np.trace(vv)*np.trace(vr))
        coord=P@(b[:,:-1]@m+b[:,-1])
        error=(coord-coord_ref)/denom
        print(j,"centered angular cos",round(co,3),"coordinate shift / reference norm",np.round(error,2))
