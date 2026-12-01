
import numpy as np
from scipy.linalg import block_diag

def spatial_metric(h,w,length=1.0):
    xy=np.array([(i,j) for i in range(h) for j in range(w)])
    d=np.sqrt(((xy[:,None]-xy[None,:])**2).sum(2))
    return .05*np.eye(h*w)+.95*np.exp(-d/length)

def geometry_original(w,b,C=None,R=None):
    n,cin,h,ww=w.shape
    if C is None: C=np.eye(cin)
    if R is None: R=np.eye(h*ww)
    lc=np.linalg.cholesky(C+1e-9*np.eye(cin))
    lr=np.linalg.cholesky(R+1e-9*np.eye(h*ww))
    f=np.einsum('ncs,cd,st->ndt',w.reshape(n,cin,-1),lc,lr,optimize=True)
    return np.concatenate([f.reshape(n,-1),b[:,None]],1)


def geometry(w,b,C=None,R=None):
    n,cin,h,ww=w.shape
    if (h,ww)==(1,1):
        return geometry_original(w,b,C,R)
    if C is None:C=np.eye(cin)
    if R is None:R=np.eye(h*ww)
    lc=np.linalg.cholesky(C+1e-9*np.eye(cin))
    lr=np.linalg.cholesky(R+1e-9*np.eye(h*ww))
    f=np.einsum('ncs,cd,st->ndt',w.reshape(n,cin,-1),lc,lr,optimize=True).reshape(n,-1)
    if cin!=3:
        ec,uc=np.linalg.eigh(C);er,ur=np.linalg.eigh(R)
        vc=uc[:,-1];vs=ur[:,-1]
        if vc.sum()<0:vc=-vc
        if vs.sum()<0:vs=-vs
        vc=np.linalg.solve(lc,vc)*np.sqrt(max(ec[-1],0))
        vs=np.linalg.solve(lr,vs)*np.sqrt(max(er[-1],0))
        v=np.kron(vc,vs);v/=np.linalg.norm(v)
        d=f@v
        perpendicular=f-d[:,None]*v[None,:]
        transverse=np.sqrt((perpendicular**2).sum(1)+b*b+1e-12)
        inhibition=np.maximum(-d,0)/transverse
        attenuation=1/np.sqrt(1+inhibition*inhibition)
        f=(f-.8*np.minimum(d,0)[:,None]*v[None,:])*attenuation[:,None]
    return np.concatenate([f,b[:,None]],1)


def sparse_weight_map(F,Fnew,primary,nnear=6,ridge=.04):
    from scipy.optimize import minimize
    n=len(F);k=len(Fnew)
    scale=np.maximum(np.linalg.norm(F,axis=1),1e-10)
    Q=F/scale[:,None]
    norms=np.maximum(np.linalg.norm(Fnew,axis=1),1e-10)
    Qnew=Fnew/norms[:,None]
    sim=Q@Qnew.T
    P=np.zeros((n,k));negative_mass=[]
    for i in range(n):
        order=np.argsort(-sim[i]);inds=[int(primary[i])]
        cutoff=max(.45,sim[i,primary[i]]-.22)
        for j in order:
            if j not in inds and sim[i,j]>=cutoff:inds.append(int(j))
            if len(inds)==nnear:break
        V=Qnew[inds];nloc=len(inds)
        A=V@V.T+ridge*np.eye(nloc)
        z=V@Q[i];z[0]+=ridge
        x0=np.zeros(nloc);x0[0]=1
        if nloc>1:
            result=minimize(lambda x:.5*x@A@x-z@x,x0,jac=lambda x:A@x-z,
                method='SLSQP',bounds=[(-.2,1.4)]*nloc,
                constraints=[{'type':'eq','fun':lambda x:x.sum()-1,
                              'jac':lambda x:np.ones_like(x)}],
                options={'ftol':1e-11,'maxiter':100})
            x=result.x if result.success else x0
        else:x=x0
        P[i,inds]=scale[i]*x/norms[inds]
        negative_mass.append(-np.minimum(x,0).sum())
    print("local affine negative coefficient mass",np.round(np.quantile(negative_mass,[0,.5,.9,1]),3))
    return P

def cone_metric(f, ridge=.15):
    n=np.linalg.norm(f,axis=1)
    c=(f@f.T)/np.maximum(n[:,None]*n[None,:],1e-15)
    c=np.clip(c,-1,1)
    # A positive-semidefinite polynomial metric on weight directions.
    return (1-ridge)*((1+c)/2)**2+ridge*np.eye(len(c))


def partition(F, importance, k, labels=None):
    n=len(F)
    m=np.maximum(np.linalg.norm(F,axis=1),1e-10)
    Q=F/m[:,None]
    s=np.maximum(importance*m*m,1e-12)
    V=Q*s[:,None];mass=s.copy()
    members=[[i] for i in range(n)]
    if labels is not None:labels=list(labels)
    removed=[]
    while len(V)>k:
        gram=V@V.T
        lens=np.sqrt(np.maximum(np.diag(gram),0))
        newlen=np.sqrt(np.maximum(lens[:,None]**2+lens[None,:]**2+2*gram,0))
        cost=2*(lens[:,None]+lens[None,:]-newlen)
        np.fill_diagonal(cost,np.inf)
        if labels is not None:
            cost[np.array(labels)[:,None]!=np.array(labels)[None,:]]=np.inf
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        dc=2*lens-mass
        drop=int(np.argmin(dc))
        if dc[drop]<cost[i,j]:
            removed.extend(members[drop]);j=drop
        else:
            if i>j:i,j=j,i
            V[i]+=V[j];mass[i]+=mass[j];members[i]+=members[j]
        V=np.delete(V,j,0);mass=np.delete(mass,j)
        del members[j]
        if labels is not None:del labels[j]
    P=np.zeros((n,k));M=np.zeros((k,n));cs=[]
    for j,g in enumerate(members):
        norm=np.linalg.norm((Q[g]*s[g,None]).sum(0))
        M[j,g]=s[g]/m[g]/max(norm,1e-15)
        P[g,j]=m[g]
        q=(Q[g]*s[g,None]).sum(0)/max(norm,1e-15)
        cs.extend((Q[g]@q).tolist())
    print("zero-pruned",len(removed),"of",n)
    return M,P,members,np.array(cs)

def fold(w,b,imp,k,C=None,R=None,labels=None):
    f=geometry(w,b,C,R)
    M,P,groups,cs=partition(f,imp,k,labels)
    wn=np.einsum('jo,oihw->jihw',M,w,optimize=True);bn=M@b
    norm=np.maximum(np.linalg.norm(geometry(wn,bn,C,R),axis=1),1e-10)
    wn/=norm[:,None,None,None];bn/=norm
    fn=geometry(wn,bn,C,R)
    # The first two layers have small, closely-spaced filter dictionaries.
    if k in (32,48):
        keep=P.sum(1)>0
        P=sparse_weight_map(f,fn,P.argmax(1))
        P[~keep]=0
    recon=P@fn
    err=((f-recon)**2*imp[:,None]).sum()/(f*f*imp[:,None]).sum()
    print('fold',len(w),'->',k,'cos',np.round(np.quantile(cs,[0,.1,.25,.5,.75,1]),3),
          'weight error',round(float(err),5),
          'sizes',np.bincount([len(g) for g in groups]).tolist())
    return wn,bn,P,groups

def input_map(w,P):
    return np.einsum('oihw,ij->ojhw',w,P,optimize=True)

def importance(S,p):
    h=S[p+'_head_W']; h=h-h.mean(0)
    vf=(h*h).sum(0)
    vr=(S[p+'_fc_W']**2).T@vf
    vh=vr+np.einsum('oihw,o->i',S[p+'_c5_W']**2,vr)
    v3=vh*(S[p+'_c4_W']**2).sum((1,2,3))
    w4=S[p+'_c4_W'].reshape(128,-1)
    v3[(w4.max(1)<=0)&(S[p+'_c4_b']<=0)]=0
    v2=np.einsum('oihw,o->i',S[p+'_c3_W']**2,v3)
    v1=np.einsum('oihw,o->i',S[p+'_c2_W']**2,v2)
    return dict(c1=v1,c2=v2,c3=v3,h=vh,r=vr,fc=vf)

def blockconv(a,b):
    o,i,h,w=a.shape; p,j,_,_=b.shape
    out=np.zeros((o+p,i+j,h,w))
    out[:o,:i]=a;out[o:,i:]=b
    return out

def build_early(S):
    ia=importance(S,'A');ib=importance(S,'B')
    # Equal total source importance, so neither species consumes the capacity.
    for d in (ia,ib):
        scale=d['c1'].sum()
        for key in d:d[key]/=scale
    imp={k:np.r_[ia[k],ib[k]] for k in ia}
    C0=.5*np.eye(3)+.5*np.ones((3,3))
    R1=spatial_metric(5,7,1.5)
    w1,b1,P1,g1=fold(np.r_[S['A_c1_W'],S['B_c1_W']],
                     np.r_[S['A_c1_b'],S['B_c1_b']],imp['c1'],48,C0,R1)
    C1=cone_metric(geometry(w1,b1,C0,R1))
    w2old=input_map(blockconv(S['A_c2_W'],S['B_c2_W']),P1)
    b2old=np.r_[S['A_c2_b'],S['B_c2_b']]
    R2=spatial_metric(3,3,1.0)
    w2,b2,P2,g2=fold(w2old,b2old,imp['c2'],48,C1,R2)
    C2=cone_metric(geometry(w2,b2,C1,R2))
    w3=input_map(blockconv(S['A_c3_W'],S['B_c3_W']),P2)
    b3=np.r_[S['A_c3_b'],S['B_c3_b']]
    return dict(c1_W=w1,c1_b=b1,c2_W=w2,c2_b=b2,
                w3=w3,b3=b3,C2=C2,P1=P1,P2=P2),imp

def build_rest(S,E,I, outpath, block_mix=.6):
    w3=E['w3'];b3=E['b3'];C2=E['C2']
    R3=spatial_metric(1,7,1.0);R4=spatial_metric(7,1,1.0)
    F3=geometry(w3,b3,C2,R3);m3=np.maximum(np.linalg.norm(F3,axis=1),1e-8)
    q3=F3/m3[:,None]
    w3n=w3/m3[:,None,None,None];b3n=b3/m3
    w4=np.r_[S['A_c4_W'],S['B_c4_W']]*m3[:,None,None,None]
    b4=np.r_[S['A_c4_b'],S['B_c4_b']]
    F4=geometry(w4,b4,np.ones((1,1)),R4)
    mh=np.maximum(np.linalg.norm(F4,axis=1),1e-8)
    q4=F4/mh[:,None]
    Ch=.2*np.ones((256,256))+.8*cone_metric(F3)*cone_metric(F4)
    w5=blockconv(S['A_c5_W'],S['B_c5_W'])
    b5=np.r_[S['A_c5_b'],S['B_c5_b']]
    R5=spatial_metric(3,3,1.0)
    F5=geometry(w5*mh[None,:,None,None],b5,Ch,R5)
    Fsig=np.concatenate([q3*mh[:,None]*np.sqrt(block_mix),
                         q4*mh[:,None]*np.sqrt(1-block_mix),F5],1)
    mr=np.maximum(np.linalg.norm(Fsig,axis=1),1e-8)
    imp=I['r']+(I['h']-I['r'])*(mh/mr)**2
    _,P,groups,cs=partition(Fsig,imp,128)
    sal=imp*mr**2
    Avg=np.zeros((128,256));Avg3=np.zeros_like(Avg)
    for j,g in enumerate(groups):
        a=sal[g];Avg[j,g]=a/a.sum()
        a3=a*(mh[g]/mr[g])**2
        Avg3[j,g]=a3/a3.sum()
    nw3=np.einsum('jo,oihw->jihw',Avg3,w3n,optimize=True)
    nb3=Avg3@b3n
    norm3=np.maximum(np.linalg.norm(geometry(nw3,nb3,C2,R3),axis=1),1e-8)
    nw3/=norm3[:,None,None,None];nb3/=norm3
    nw4=np.einsum('jo,oihw->jihw',Avg,w4/mr[:,None,None,None],optimize=True)
    nb4=Avg@(b4/mr)
    nw5=np.einsum('jo,oihw->jihw',Avg/mr[None,:],input_map(w5,P),optimize=True)
    nb5=Avg@(b5/mr)
    att=np.r_[S['A_att_v'],S['B_att_v']]@P*.5
    fw=blockconv(S['A_fc_W'][:,:,None,None],S['B_fc_W'][:,:,None,None])
    fw=input_map(fw,P);fb=np.r_[S['A_fc_b'],S['B_fc_b']]
    print('residual fold cosine quantiles',np.round(np.quantile(cs,[0,.1,.25,.5,.75,1]),3))
    print('residual groups cross-source',sum(any(i<128 for i in g) and any(i>=128 for i in g) for g in groups),
          'sizes',np.bincount([len(g) for g in groups]).tolist())

    # A weight-space metric for the final affine layer, including both residual paths.
    NF3=geometry(nw3,nb3,C2,R3);NF4=geometry(nw4,nb4,np.ones((1,1)),R4)
    nh=np.linalg.norm(NF4,axis=1)
    NCh=.2*np.ones((128,128))+.8*cone_metric(NF3)*cone_metric(NF4)
    NF5=geometry(nw5*nh[None,:,None,None],nb5,NCh,R5)
    ng=np.linalg.norm(NF5,axis=1)
    Cr=NCh*nh[:,None]*nh[None,:]+cone_metric(NF5)*ng[:,None]*ng[None,:]
    Cr=.8*Cr+.2*np.diag(np.diag(Cr))
    fwn=[];fbn=[];Pfs=[]
    for start in (0,64):
        wa,ba,pf,gf=fold(fw[start:start+64],fb[start:start+64],I['fc'][start:start+64],
                         32,Cr,np.ones((1,1)))
        fwn.append(wa[:,:,0,0]);fbn.append(ba);Pfs.append(pf)
    from scipy.linalg import block_diag
    Pf=block_diag(*Pfs)
    ha=S['A_head_W']-S['A_head_W'].mean(0)
    hb=S['B_head_W']-S['B_head_W'].mean(0)
    head=block_diag(ha,hb)@Pf
    bias=np.r_[S['A_head_b']-S['A_head_b'].mean(),
               S['B_head_b']-S['B_head_b'].mean()]
    D={k:E[k] for k in ['c1_W','c1_b','c2_W','c2_b']}
    D.update(c3_W=nw3,c3_b=nb3,c4_W=nw4,c4_b=nb4,c5_W=nw5,c5_b=nb5,
             att_v=att,fc_W=np.r_[tuple(fwn)],fc_b=np.r_[tuple(fbn)],head_W=head,head_b=bias)
    D={k:np.asarray(v,dtype=np.float64) for k,v in D.items()}
    np.savez(outpath,**D)
    np.savez(outpath.replace('.npz','_geometry.npz'),P=P,Pf=Pf,Cr=Cr,Avg=Avg,Avg3=Avg3)
    print('saved',outpath,'numbers',sum(v.size for v in D.values()),
          'finite',all(np.isfinite(v).all() for v in D.values()))
    return D
