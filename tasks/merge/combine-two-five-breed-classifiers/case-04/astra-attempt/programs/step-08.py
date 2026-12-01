# WHY: Jointly minimize a weight-product reconstruction and filter-dispersion objective.
import numpy as np, sys
p='/work/merge_weight.py'
s=open(p).read()
insert=r'''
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
'''
s=s.replace('def compress(',insert+'\ndef compress(')
s=s.replace('cov_mix=.5,cov_cluster=False):','cov_mix=.5,cov_cluster=False,joint_opt=False):')
s=s.replace('''    if Pfull is not None:
        M=refine_centres(G,D,M,Pfull,cov_mix)''',
'''    if Pfull is not None:
        if joint_opt and soft_beta is not None:
            D,M=joint_folding(G,n,D,M,Pfull,cov_mix,soft_beta)
        else:
            M=refine_centres(G,D,M,Pfull,cov_mix)''')
s=s.replace('cov_mix=.5, cov_cluster=False):','cov_mix=.5, cov_cluster=False, joint_opt=False):')
s=s.replace('Pfull if product_refine else None,cov_mix,cov_cluster)',
            'Pfull if product_refine else None,cov_mix,cov_cluster,joint_opt)')
open(p,'w').write(s)
sys.path.insert(0,'/work')
from merge_weight import build
z=np.load('/work/sources.npz')
rec=build(z,'/work/weight_merge_v5.npz',conv_prune=True,soft_beta=.5,
          product_refine=True,cov_cluster=True,joint_opt=True)
