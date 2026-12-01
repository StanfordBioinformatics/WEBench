
import numpy as np
from scipy.linalg import block_diag

def spatial_metric(h,w,rho):
    p=np.stack(np.indices((h,w)),axis=-1).reshape(-1,2)
    return rho**np.abs(p[:,None]-p[None,:]).sum(2)

def gram(v,b,C,S,bias_weight=1.):
    return np.einsum('ics,cd,st,jdt->ij',v,C,S,v,optimize=True)+bias_weight*np.outer(b,b)

def cluster_kernel(K,weight,k,labels=None):
    n=len(K)
    groups=[{i} for i in range(n)]
    sums=np.diag(weight).copy()
    def lengths(x): return np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',x,K,x),1e-30))
    lens=lengths(sums)
    while len(groups)>k:
        cross=sums@K@sums.T
        joint=np.sqrt(np.maximum(lens[:,None]**2+lens[None,:]**2+2*cross,1e-30))
        cost=lens[:,None]+lens[None,:]-joint
        np.fill_diagonal(cost,np.inf)
        if labels is not None:
            lab=np.array([labels[next(iter(g))] for g in groups])
            cost[lab[:,None]!=lab[None,:]]=np.inf
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        if i>j:i,j=j,i
        sums[i]+=sums[j]; groups[i]|=groups[j]
        sums=np.delete(sums,j,axis=0); groups.pop(j)
        lens=lengths(sums)
    # Exact coordinate improvements of the same spherical weight objective.
    for sweep in range(20):
        moved=0
        order=np.argsort(-weight) if sweep%2==0 else np.argsort(weight)
        for i in order:
            old=next(g for g in range(k) if i in groups[g])
            if len(groups[old])==1:continue
            dots=sums@K[:,i]
            add=np.sqrt(np.maximum(lens**2+2*weight[i]*dots+weight[i]**2,1e-30))-lens
            remaining=np.sqrt(max(lens[old]**2-2*weight[i]*dots[old]+weight[i]**2,1e-30))
            gain=add+remaining-lens[old]
            gain[old]=-np.inf
            if labels is not None:
                for g in range(k):
                    if labels[next(iter(groups[g]))]!=labels[i]:gain[g]=-np.inf
            new=int(np.argmax(gain))
            if gain[new]>1e-10:
                groups[old].remove(i);groups[new].add(i)
                sums[old,i]=0;sums[new,i]=weight[i]
                lens=lengths(sums);moved+=1
        if moved==0:break
    # Stable ordering by first original channel.
    ix=np.argsort([min(g) for g in groups])
    return [groups[i] for i in ix], sums[ix], lens[ix]


def simplex_project(v):
    u=np.sort(v,axis=1)[:,::-1]
    css=np.cumsum(u,axis=1)-1
    ok=u-css/np.arange(1,v.shape[1]+1)[None,:]>0
    ix=ok.sum(1)-1
    theta=css[np.arange(len(v)),ix]/(ix+1)
    return np.maximum(v-theta[:,None],0)

def convex_transfer(K, sums, lens, hard, beta=.5):
    # Fit normalized kernel coefficients, penalizing dispersion among selected kernels.
    centres=sums/lens[:,None]
    cc=centres@K@centres.T
    cross=K@centres.T
    a=hard.copy()
    L=max(2*(1-beta)*np.linalg.eigvalsh(cc)[-1],1e-10)
    y=a.copy();t=1.
    for it in range(1000):
        nxt=simplex_project(y-(2*(1-beta)*(y@cc)-2*cross)/L)
        tn=(1+np.sqrt(1+4*t*t))/2
        yn=nxt+(t-1)/tn*(nxt-a)
        if np.max(np.abs(nxt-a))<1e-10:
            a=nxt;break
        a,y,t=nxt,yn,tn
    error=1-2*np.sum(a*cross,1)+np.sum((a@cc)*a,1)
    dispersion=1-np.sum((a@cc)*a,1)
    return a,error,dispersion


def refine_centres(G, D, M, Pfull, mix=.5):
    P=(1-mix)*np.diag(np.diag(Pfull))+mix*Pfull
    H=D.T@P@D
    T=D.T@P
    F=M.copy()
    def loss(F):
        return float(np.sum(P*G)-2*np.sum((T@G)*F)+np.sum((H@F@G)*F))
    before=loss(F)
    for sweep in range(100):
        maxchange=0.
        for j in range(len(F)):
            direction=T[j]-H[j]@F+H[j,j]*F[j]
            n=np.sqrt(max(float(direction@G@direction),1e-30))
            new=direction/n
            diff=new-F[j]
            maxchange=max(maxchange,float(diff@G@diff))
            F[j]=new
        if maxchange<1e-12:break
    after=loss(F)
    shift=np.einsum('ij,jk,ik->i',F-M,G,F-M)
    print(' product correction: relative objective',
          round(before/max(np.sum(P*G),1e-30),5),'->',
          round(after/max(np.sum(P*G),1e-30),5),
          'kernel drift RMS/max',np.round([np.sqrt(np.mean(shift)),np.sqrt(max(shift))],4))
    return F


def covariant_clusters(G,n,k,Pfull,labels=None,mix=.5):
    P=(1-mix)*np.diag(np.diag(Pfull))+mix*Pfull
    N=len(n)
    D=np.diag(n)
    F=np.diag(1/n)
    groups=[{i} for i in range(N)]
    while len(groups)>k:
        H=D.T@P@D
        T=D.T@P
        R=T-H@F
        FF=F@G@F.T
        RR=R@G@R.T
        FR=F@G@R.T
        h=np.diag(H);r=np.diag(FR)
        a=h[:,None]+H
        b=h[None,:]+H
        q2=(np.diag(RR)[:,None]+np.diag(RR)[None,:]+2*RR+
            a*a+b*b+2*a*b*FF+
            2*a*(r[:,None]+FR)+2*b*(FR.T+r[None,:]))
        qnorm=np.sqrt(np.maximum(q2,1e-30))
        cost=(2*r[:,None]+2*r[None,:]+2*h[:,None]+2*h[None,:]+
              2*H*(FF+1)-2*qnorm)
        np.fill_diagonal(cost,np.inf)
        if labels is not None:
            lab=np.array([labels[next(iter(g))] for g in groups])
            cost[lab[:,None]!=lab[None,:]]=np.inf
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        if i>j:i,j=j,i
        newF=(R[i]+R[j]+a[i,j]*F[i]+b[i,j]*F[j])/qnorm[i,j]
        groups[i]|=groups[j];groups.pop(j)
        D[:,i]+=D[:,j];D=np.delete(D,j,axis=1)
        F[i]=newF;F=np.delete(F,j,axis=0)
    F=refine_centres(G,D,F,Pfull,mix)
    # Coordinate moves with an exact tensor-objective change, keeping every group nonempty.
    for sweep in range(6):
        moved=0
        for i in np.argsort(-n*n*np.diag(P)):
            old=next(g for g in range(k) if i in groups[g])
            if len(groups[old])<=1:continue
            FF=F@G@F.T
            R=(P[i]-(P[i]@D)@F)@G@F.T
            change=-2*n[i]*(R-R[old])+n[i]**2*P[i,i]*(2-2*FF[old])
            change[old]=np.inf
            if labels is not None:
                for g in range(k):
                    if labels[next(iter(groups[g]))]!=labels[i]:change[g]=np.inf
            new=int(np.argmin(change))
            if change[new]<-1e-10:
                groups[old].remove(i);groups[new].add(i)
                D[i,old]=0;D[i,new]=n[i];moved+=1
        if not moved:break
        F=refine_centres(G,D,F,Pfull,mix)
    ix=np.argsort([min(g) for g in groups])
    return [groups[i] for i in ix],F[ix],D[:,ix]


def joint_folding(G,n,D,M,Pfull,mix=.5,beta=.5,outer=16):
    P=(1-mix)*np.diag(np.diag(Pfull))+mix*Pfull
    P=P*n[:,None]*n[None,:]
    diag=np.diag(P).copy()
    Q=P-beta*np.diag(diag)
    K=G/n[:,None]/n[None,:]
    A=D/n[:,None]
    F=M*n[None,:]
    A=simplex_project(A)
    base=float(np.sum(P*K)+beta*np.sum(diag))
    def objective(A,F):
        cross=K@F.T
        CC=F@K@F.T
        return base-2*np.sum((P@cross)*A)+np.sum((Q@A@CC)*A)
    start=objective(A,F)
    initial=F.copy()
    Qn=Q/np.sqrt(diag[:,None]*diag[None,:])
    Lq=max(float(np.linalg.eigvalsh(Qn)[-1]),1e-12)
    last=start
    for step in range(outer):
        cross=K@F.T
        CC=F@K@F.T
        target=P@cross
        L=max(2*Lq*float(np.linalg.eigvalsh(CC)[-1]),1e-12)
        y=A.copy();t=1.
        for it in range(600):
            grad=2*(Q@y@CC-target)/diag[:,None]
            nxt=simplex_project(y-grad/L)
            tn=(1+np.sqrt(1+4*t*t))/2
            yn=nxt+(t-1)/tn*(nxt-A)
            if np.max(np.abs(nxt-A))<1e-9:
                A=nxt;break
            A,y,t=nxt,yn,tn
        H=A.T@Q@A;T=A.T@P
        for sweep in range(80):
            maxchange=0.
            for j in range(len(F)):
                direction=T[j]-H[j]@F+H[j,j]*F[j]
                norm=np.sqrt(max(float(direction@K@direction),1e-30))
                if norm<1e-14:continue
                nxt=direction/norm
                diff=nxt-F[j]
                maxchange=max(maxchange,float(diff@K@diff))
                F[j]=nxt
            if maxchange<1e-12:break
        current=objective(A,F)
        if abs(last-current)<1e-8*max(base,1e-15):break
        last=current
    CC=F@K@F.T;cross=K@F.T
    recon=np.sum(P*K)-2*np.sum((P@cross)*A)+np.sum((P@A@CC)*A)
    disp=np.sum(diag*(1-np.sum((A@CC)*A,1)))
    drift=np.einsum('ij,jk,ik->i',F-initial,K,F-initial)
    print(' joint folding objective',round(start/base,6),'->',round(objective(A,F)/base,6),
          'product error',round(float(recon/np.sum(P*K)),5),
          'dispersion',round(float(disp/sum(diag)),5),
          'mean support',round(float((A>1e-5).sum(1).mean()),2),
          'kernel drift RMS/max',np.round([np.sqrt(np.mean(drift)),np.sqrt(max(drift))],3))
    return n[:,None]*A,F/n[None,:]

def compress(v,b,k,C,S,importance,labels=None,soft_beta=None,Pfull=None,cov_mix=.5,cov_cluster=False,joint_opt=False):
    G=gram(v,b,C,S)
    n=np.sqrt(np.maximum(np.diag(G),1e-20))
    K=G/n[:,None]/n[None,:]
    K=(K+K.T)/2
    np.fill_diagonal(K,1.)
    weight=importance*n*n
    weight=weight/max(np.mean(weight),1e-30)
    groups,sums,lens=cluster_kernel(K,weight,k,labels)
    M=sums/lens[:,None]/n[None,:]
    newv=np.einsum('oi,ics->ocs',M,v)
    newb=M@b
    D=np.zeros((len(v),k))
    for g,inds in enumerate(groups):
        for i in inds:D[i,g]=n[i]
    if cov_cluster:
        groups,M,D=covariant_clusters(G,n,k,Pfull,labels,cov_mix)
        sums=M*n[None,:]
        lens=np.ones(k)
        newv=np.einsum('oi,ics->ocs',M,v)
        newb=M@b
    if soft_beta is not None:
        hard=(D>0).astype(float)
        aa,ee,dd=convex_transfer(K,sums,lens,hard,soft_beta)
        D=n[:,None]*aa
        print(' convex reconstruction',round(float(np.dot(weight,ee)/sum(weight)),5),
              'dispersion',round(float(np.dot(weight,dd)/sum(weight)),5),
              'mean support',round(float((aa>1e-5).sum(1).mean()),2))
    if Pfull is not None:
        if joint_opt and soft_beta is not None:
            D,M=joint_folding(G,n,D,M,Pfull,cov_mix,soft_beta)
        else:
            M=refine_centres(G,D,M,Pfull,cov_mix)
        newv=np.einsum('oi,ics->ocs',M,v)
        newb=M@b
    Kg=gram(newv,newb,C,S)
    Kg/=np.sqrt(np.diag(Kg))[:,None]*np.sqrt(np.diag(Kg))[None,:]
    # A fixed PSD polynomial metric on kernel directions, with a diagonal floor.
    Cnext=.1*np.eye(k)+.9*(.375*np.ones((k,k))+.5*Kg+.125*Kg*Kg)
    cos=np.array([((K@sums.T)/lens[None,:])[i,g] for g,inds in enumerate(groups) for i in []]) if False else np.zeros(len(v))
    for g,inds in enumerate(groups):
        for i in inds: cos[i]=(K[i]@sums[g])/lens[g]
    error=np.sum(weight*2*(1-cos))/np.sum(weight)
    sizes=[len(g) for g in groups]
    print(' compress',len(v),'->',k,'weighted relative error',round(float(error),5),
          'cos quantiles',np.round(np.quantile(cos,[0,.25,.5,.75,1]),3),
          'group sizes',np.unique(sizes,return_counts=True))
    return newv,newb,D,Cnext,{'groups':groups,'cos':cos,'error':error}

def build(z, filename, rho=(.85,.65,.45,.5), dense_threshold=.9,
          within_dense=True, channel_metric=True, importance_power=1., conv_prune=False, soft_beta=None, product_refine=False, cov_mix=.5, cov_cluster=False, joint_opt=False):
    active={s:np.linalg.norm(z[s+'_f1_W'],axis=1)>=dense_threshold for s in ['A','B']}
    heads={}
    for s in ['A','B']:
        h=z[s+'_f2_W'];heads[s]=h-h.mean(0,keepdims=True)
    imp={};pcov={}
    keep={}
    for ss in ['A','B']:
        for ll in ['c1','c2','c3','f1']:
            ww=z[ss+'_'+ll+'_W']
            if ll=='f1':keep[ss+'_'+ll]=active[ss]
            elif conv_prune and ll in ['c2','c3']:
                keep[ss+'_'+ll]=np.linalg.norm(ww.reshape(len(ww),-1),axis=1)>=.7
            else:keep[ss+'_'+ll]=np.ones(len(ww),dtype=bool)
    for s in ['A','B']:
        p=np.sum(heads[s]**2,axis=0)*active[s]
        imp[s+'_f1']=p
        pcov[s+'_f1']=heads[s].T@heads[s]
        wf=z[s+'_f1_W'].reshape(64,64,16)
        pcov[s+'_c3']=np.einsum('ois,ojs,o->ij',wf,wf,p,optimize=True)
        p=(z[s+'_f1_W'].reshape(64,64,16)**2*p[:,None,None]).sum((0,2))
        p*=keep[s+'_c3']
        imp[s+'_c3']=p
        for l,prev in [('c3','c2'),('c2','c1')]:
            ww=z[s+'_'+l+'_W'].reshape(len(p),-1,z[s+'_'+l+'_W'].shape[2]*z[s+'_'+l+'_W'].shape[3])
            pcov[s+'_'+prev]=np.einsum('ois,ojs,o->ij',ww,ww,p,optimize=True)
            p=(z[s+'_'+l+'_W']**2*p[:,None,None,None]).sum((0,2,3))
            p*=keep[s+'_'+prev]
            imp[s+'_'+prev]=p
    result={};records={}
    C=.2*np.eye(3)+.8*np.ones((3,3))
    D=np.eye(3)
    for layer,k,r in zip(['c1','c2','c3','f1'],[16,32,64,64],rho):
        vv=[];bb=[];pp=[];lab=[];sizes=[]
        for si,s in enumerate(['A','B']):
            w=z[s+'_'+layer+'_W'];b=z[s+'_'+layer+'_b']
            if layer=='f1':
                w=w.reshape(64,64,4,4)
                sel=active[s]
            else:
                sel=np.ones(len(w),dtype=bool)
                if conv_prune and layer in ['c2','c3']:
                    sel=np.linalg.norm(w.reshape(len(w),-1),axis=1)>=.7
            n,c,h,t=w.shape
            oldD=D if layer=='c1' else D[si*c:(si+1)*c]
            transformed=np.einsum('ichw,cd->idhw',w,oldD,optimize=True)
            vv.append(transformed[sel].reshape(sum(sel),-1,h*t))
            bb.append(b[sel]);pp.append(imp[s+'_'+layer][sel])
            lab.extend([si]*sum(sel));sizes.append((c,h,t,sel))
        v=np.concatenate(vv);b=np.concatenate(bb);p=np.concatenate(pp)
        Pfull=block_diag(*[pcov[ss+'_'+layer][np.ix_(sizes[si][3],sizes[si][3])]
                           for si,ss in enumerate(['A','B'])])
        p=np.maximum(p,1e-12)**importance_power
        if not channel_metric:C=np.eye(v.shape[1])
        print(layer)
        nv,nb,Ds,C,record=compress(v,b,k,C,spatial_metric(h,t,r),p,
                                     np.array(lab) if layer=='f1' and within_dense else None,
                                     soft_beta if layer!='f1' else None,
                                     Pfull if product_refine else None,cov_mix,cov_cluster,joint_opt)
        result[layer+'_W']=nv.reshape((k,-1) if layer=='f1' else (k,nv.shape[1],h,t))
        result[layer+'_b']=nb
        records[layer]=record
        if layer=='f1' or (conv_prune and layer in ['c2','c3']):
            original_n=64 if layer in ['c3','f1'] else 32
            D=np.zeros((2*original_n,k))
            offset=0
            for si,s in enumerate(['A','B']):
                ii=np.where(sizes[si][3])[0]+si*original_n
                D[ii]=Ds[offset:offset+len(ii)];offset+=len(ii)
        else:D=Ds
    result['f2_W']=block_diag(heads['A'],heads['B'])@D
    result['f2_b']=np.concatenate([z[s+'_f2_b']-z[s+'_f2_b'].mean() for s in ['A','B']])
    np.savez(filename,**{k:np.asarray(v,dtype=np.float64) for k,v in result.items()})
    return records
