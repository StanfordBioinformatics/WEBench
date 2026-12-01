# WHY: Build a weight-only attention coefficient metric including query/key sensitivity and second-order mean terms.
import numpy as np, math, time
from scipy.special import ndtr, eval_hermitenorm
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
old=np.load('/work/tensor_setup_relative.npz')
st=np.load('/work/position_scale_statistics.npz')
rm=np.load('/work/relative_metric.npz')
d=128;P=np.eye(d)-np.ones((d,d))/d
scales=st['scales'];R=st['R'];Ce=st['Ce'];me=st['me']
E=w['tok_emb'];F=w['pos_emb'];prior=old['prior']
root=np.sqrt(prior[:,None])*(E-me)
Dg=P@np.diag(w['l0_ln1_g'])
beta=w['l0_ln1_b']
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
O=w['l0_attn_proj_w'];Hs=rm['H']
heads=[]
for j in range(4):
    sl=slice(32*j,32*(j+1))
    q=Q[:,sl];k=K[:,sl];v=V[:,sl];o=O[sl]
    Tv=Dg@v@o;Tq=Dg@q;Tk=Dg@k
    vp=(R+beta)@v@o
    qp=(R+beta)@q+bq[sl]
    kp=R@k
    bi=np.trace(Tq@Tk.T@Ce)/np.sqrt(32)
    heads.append((Tv,Tq,Tk,vp,qp,kp,bi))
means=rm['mean_by_pos'].copy()
Cnew=np.empty_like(rm['cov_by_pos'])
corrections=[]
start=time.time()
for t in range(128):
    n=t+1
    white=np.zeros((n,65,128));white[t]=root
    dm=np.zeros(128)
    for j,(Tv,Tq,Tk,vp,qp,kp,bi) in enumerate(heads):
        p=Hs[j,t,:n]
        avg=p@vp[:n];Dval=p[:,None]*(vp[:n]-avg)
        qs=Tq@kp[:n].T/(scales[t]*np.sqrt(32))
        avec=Tk@qp[t]/np.sqrt(32)
        keycoeff=avec[None,:]/scales[:n,None]
        whitekey=keycoeff@root.T
        white+=(p/scales[:n])[:,None,None]*(root@Tv)[None,:,:]
        white+=whitekey[:,:,None]*Dval[:,None,:]
        white[t]+=root@qs@Dval
        # Formal second-order contractions of the score/value coefficients.
        wq=root@qs
        Sc=wq.T@wq+np.diag(np.sum(whitekey**2,axis=1))
        cross=wq.T@whitekey[t]
        Sc[:,t]+=cross;Sc[t,:]+=cross
        diag=np.diag(Sc)
        Sp=Sc@p
        dp=.5*p*(diag-2*Sp+2*p@Sp-p@diag)
        dm+=dp@vp[:n]
        dm+=np.sum(p*(1-p)/scales[:n]**2)*(avec@Ce@Tv)
        et=np.zeros(n);et[t]=1
        dm+=(qs@(p[t]*(et-p)))@Ce@Tv/scales[t]
        dm+=p[t]*bi/scales[t]**2*(vp[t]-avg)
    flat=white.reshape(-1,128)
    Cnew[t]=flat.T@flat
    means[t]+=dm
    corrections.append(np.linalg.norm(dm))
print('coefficient contraction seconds',time.time()-start)
print('second-order mean correction norm quantiles',np.quantile(corrections,[0,.1,.5,.9,1]))
print('mean covariance traces before/after',np.trace(rm['cov_by_pos'],axis1=1,axis2=2).mean(),
      np.trace(Cnew,axis1=1,axis2=2).mean())
mz_t=[];Cz_t=[]
for m,C in zip(means,Cnew):
    pm=m@P;pc=P@C@P
    scale=np.sqrt((np.trace(pc)+pm@pm)/128+1e-5)
    mz_t.append(pm/scale);Cz_t.append(pc/scale**2)
mz_t=np.array(mz_t);Cz_t=np.array(Cz_t)
mz=mz_t.mean(0);dc=mz_t-mz
Cz=Cz_t.mean(0)+dc.T@dc/128
Cz=.97*Cz+.03*np.trace(Cz)/127*P
Z=old['Z'];ev,u=np.linalg.eigh(Z.T@Cz@Z)
L=(u*np.sqrt(np.maximum(ev,1e-10)))@u.T
Li=(u/np.sqrt(np.maximum(ev,1e-10)))@u.T
g=old['g'];hc=mz*g+w['l0_ln2_b']
N=L@Z.T@(g[:,None]*w['l0_mlp_in_w'])
c=hc@w['l0_mlp_in_w']+w['l0_mlp_in_b']
def cf(c,v,nmax):
    s=np.sqrt(1+v);u=c/s;ph=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*ph,ndtr(u)+c/s**3*ph]
    for n in range(2,nmax+1):
        f.append((-1.)**n*ph/s**(n-1)*(eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.array(f)
S=N.T@N;fs=cf(c,np.diag(S),10);G=old['G']
RR=np.zeros_like(G);power=np.ones_like(S)
for k in range(8):
    if k:power=power*S/k
    RR+=G*power*np.outer(fs[k+1],fs[k+1])
ev,U=np.linalg.eigh(N@RR@N.T);U=U[:,-20:][:,::-1]
data={k:old[k] for k in old.files}
data.update(N=N,c=c,L=L,Li=Li,hcenter=hc,U=U,B=U.T@N,Cz=Cz,mz=mz)
np.savez('/work/tensor_setup_sensitive.npz',**data)
np.savez('/work/sensitive_metric.npz',mean_by_pos=means,cov_by_pos=Cnew,mean_z_by_pos=mz_t,cov_z_by_pos=Cz_t)
print('retained tensor-gradient energy',ev[-20:].sum()/ev.sum(),'mean norm',np.linalg.norm(mz))
A=(Z@Li@U)/g[:,None];B=U.T@N;b=c-hc@(A@B)
np.savez('/work/sensitive_init.npz',A=A,B=B,b_in=b)
