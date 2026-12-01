# WHY: Check robustness of angular weight comparisons across predetermined directions derived from supplied weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55;br=B+D[4][1]/1.55
vecs={}
for j in [0,2,4]:
    v=np.linalg.svd(D[j][0],full_matrices=False)[2][0]
    if v[:-1].mean()<0:v=-v
    vecs[str(j)]=v
vecs['uniform']=np.ones(129)/np.sqrt(129)
P=np.eye(12)-np.ones((12,12))/12
def comp(a,c,v):
    na=np.linalg.norm(a,axis=1); nc=np.linalg.norm(c,axis=1)
    rs=na[:,None]*nc[None,:]
    r=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    p=np.clip(a@v/na,-1,1)[:,None];q=np.clip(c@v/nc,-1,1)[None,:]
    rt=lambda z:np.sqrt(np.maximum(0,1-z*z))
    k=rs*(r/4+(r*(np.arcsin(r)+np.arcsin(p)+np.arcsin(q))+rt(r)+q*rt(p)+p*rt(q))/(2*np.pi))
    ma=(na+a@v)/np.sqrt(2*np.pi);mc=(nc+c@v)/np.sqrt(2*np.pi)
    return k-np.outer(ma,mc),ma,mc
print("direction cosines",np.array([[x@y for y in vecs.values()] for x in vecs.values()]))
for name in ['0','uniform','2']:
    v=vecs[name]
    for scale in [4,8,12]:
        ref=ar+(scale-1)*np.outer(ar@v,v)
        kr,mr,_=comp(ref,ref,v)
        yr=P@br[:,:-1]
        vr=yr@kr@yr.T
        cr=P@(br[:,:-1]@mr+br[:,-1])
        den=np.sqrt(np.maximum(np.diag(vr),1e-20))
        print("\nDirection",name,"scale",scale,"columns: candidate, centered-cosine, offset-RMS, max-offset")
        for j,(d,e) in enumerate(D):
            a=A+d;b=B+e;a=a+(scale-1)*np.outer(a@v,v)
            k,m,_=comp(a,a,v);kc,_,_=comp(a,ref,v)
            y=P@b[:,:-1];vv=y@k@y.T;cross=y@kc@yr.T
            co=np.trace(cross)/np.sqrt(np.trace(vv)*np.trace(vr))
            error=(P@(b[:,:-1]@m+b[:,-1])-cr)/den
            print(j,round(co,3),round(np.sqrt(np.mean(error**2)),3),round(np.max(np.abs(error)),3))
u,s,v=np.linalg.svd(D[4][0],full_matrices=False)
u=u[:,:12];v=v[:12]
for j in [0,2,5,7,9]:
    d=D[j][0]
    print("cand",j,"outside rollback leading left/right spaces",
          np.linalg.norm(d-u@(u.T@d))/np.linalg.norm(d),
          np.linalg.norm(d-(d@v.T)@v)/np.linalg.norm(d))
