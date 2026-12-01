# WHY: Implement and run weight-only channel clustering and outgoing-weight transfer.
import numpy as np, os
code = r'''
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

def compress(v,b,k,C,S,importance,labels=None):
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
    Kg=gram(newv,newb,C,S)
    Kg/=np.sqrt(np.diag(Kg))[:,None]*np.sqrt(np.diag(Kg))[None,:]
    # A fixed PSD polynomial metric on kernel directions, with a diagonal floor.
    Cnext=.1*np.eye(k)+.9*(.375*np.ones((k,k))+.5*Kg+.125*Kg*Kg)
    cos=np.sum((K@sums.T)/lens[None,:]*(D>0),axis=1)
    error=np.sum(weight*2*(1-cos))/np.sum(weight)
    sizes=[len(g) for g in groups]
    print(' compress',len(v),'->',k,'weighted relative error',round(float(error),5),
          'cos quantiles',np.round(np.quantile(cos,[0,.25,.5,.75,1]),3),
          'group sizes',np.unique(sizes,return_counts=True))
    return newv,newb,D,Cnext,{'groups':groups,'cos':cos,'error':error}

def build(z, filename, rho=(.85,.65,.45,.5), dense_threshold=.9,
          within_dense=True, channel_metric=True, importance_power=1.):
    active={s:np.linalg.norm(z[s+'_f1_W'],axis=1)>=dense_threshold for s in ['A','B']}
    heads={}
    for s in ['A','B']:
        h=z[s+'_f2_W'];heads[s]=h-h.mean(0,keepdims=True)
    imp={}
    for s in ['A','B']:
        p=np.sum(heads[s]**2,axis=0)*active[s]
        imp[s+'_f1']=p
        p=(z[s+'_f1_W'].reshape(64,64,16)**2*p[:,None,None]).sum((0,2))
        imp[s+'_c3']=p
        for l,prev in [('c3','c2'),('c2','c1')]:
            p=(z[s+'_'+l+'_W']**2*p[:,None,None,None]).sum((0,2,3))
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
            else:sel=np.ones(len(w),dtype=bool)
            n,c,h,t=w.shape
            oldD=D if layer=='c1' else D[si*c:(si+1)*c]
            transformed=np.einsum('ichw,cd->idhw',w,oldD,optimize=True)
            vv.append(transformed[sel].reshape(sum(sel),-1,h*t))
            bb.append(b[sel]);pp.append(imp[s+'_'+layer][sel])
            lab.extend([si]*sum(sel));sizes.append((c,h,t,sel))
        v=np.concatenate(vv);b=np.concatenate(bb);p=np.concatenate(pp)
        p=np.maximum(p,1e-12)**importance_power
        if not channel_metric:C=np.eye(v.shape[1])
        print(layer)
        nv,nb,Ds,C,record=compress(v,b,k,C,spatial_metric(h,t,r),p,
                                     np.array(lab) if layer=='f1' and within_dense else None)
        result[layer+'_W']=nv.reshape((k,-1) if layer=='f1' else (k,nv.shape[1],h,t))
        result[layer+'_b']=nb
        records[layer]=record
        if layer=='f1':
            D=np.zeros((128,k))
            offset=0
            for si,s in enumerate(['A','B']):
                ii=np.where(active[s])[0]+si*64
                D[ii]=Ds[offset:offset+len(ii)];offset+=len(ii)
        else:D=Ds
    result['f2_W']=block_diag(heads['A'],heads['B'])@D
    result['f2_b']=np.concatenate([z[s+'_f2_b']-z[s+'_f2_b'].mean() for s in ['A','B']])
    np.savez(filename,**{k:np.asarray(v,dtype=np.float64) for k,v in result.items()})
    return records
'''
open('/work/merge_weight.py','w').write(code)
import sys
sys.path.insert(0,'/work')
from merge_weight import build
z=np.load('/work/sources.npz')
rec=build(z,'/work/weight_merge_v1.npz')
for layer in rec:
    print(layer,'groups', [sorted(g) for g in rec[layer]['groups']])
