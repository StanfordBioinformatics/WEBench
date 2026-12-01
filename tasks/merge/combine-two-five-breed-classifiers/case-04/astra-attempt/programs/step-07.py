# WHY: Optimize channel groups against a fixed adjacent-layer tensor reconstruction objective.
import numpy as np, sys
p='/work/merge_weight.py'
s=open(p).read()
insert=r'''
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
'''
s=s.replace('def compress(',insert+'\ndef compress(')
s=s.replace('Pfull=None,cov_mix=.5):','Pfull=None,cov_mix=.5,cov_cluster=False):')
s=s.replace('newv=np.einsum(\'oi,ics->ocs\',M,v)\n    newb=M@b\n    D=np.zeros',
'''newv=np.einsum('oi,ics->ocs',M,v)
    newb=M@b
    D=np.zeros''',1)
needle='''    if soft_beta is not None:
        hard=(D>0).astype(float)'''
s=s.replace(needle,'''    if cov_cluster:
        groups,M,D=covariant_clusters(G,n,k,Pfull,labels,cov_mix)
        sums=M*n[None,:]
        lens=np.ones(k)
        newv=np.einsum('oi,ics->ocs',M,v)
        newb=M@b
    if soft_beta is not None:
        hard=(D>0).astype(float)''')
s=s.replace('product_refine=False, cov_mix=.5):',
            'product_refine=False, cov_mix=.5, cov_cluster=False):')
s=s.replace('Pfull if product_refine else None,cov_mix)',
            'Pfull if product_refine else None,cov_mix,cov_cluster)')
open(p,'w').write(s)
sys.path.insert(0,'/work')
from merge_weight import build
z=np.load('/work/sources.npz')
rec=build(z,'/work/weight_merge_v4.npz',conv_prune=True,soft_beta=.5,
          product_refine=True,cov_cluster=True)
