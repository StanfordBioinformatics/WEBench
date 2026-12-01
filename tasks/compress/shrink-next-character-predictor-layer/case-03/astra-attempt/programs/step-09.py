# WHY: Construct a downstream importance metric entirely from parameter products and formal coefficient contractions.
import numpy as np, math
from scipy.special import ndtr, eval_hermitenorm
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
z=np.load('/work/tensor_setup.npz')
d=128; P=np.eye(d)-np.ones((d,d))/d
prior=z['prior']
def cf(c,v,nmax):
    s=np.sqrt(1+v); u=c/s; phi=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    fs=[c*ndtr(u)+v/s*phi,ndtr(u)+c/s**3*phi]
    for n in range(2,nmax+1):
        fs.append((-1.)**n*phi/s**(n-1)*(eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.asarray(fs)
def ln_metric(mu,C,g,b):
    pc=P@C@P; pm=mu@P
    total=np.trace(pc)+pm@pm
    s=np.sqrt(total/d+1e-5)
    L=P@np.diag(g)/s
    J=(P-np.outer(pm,pm)/(total+1e-8))@np.diag(g)/s
    return mu@L+b,L.T@C@L,L,J
def attention_metric(mu,C,l):
    mh,Ch,L,J=ln_metric(mu,C,w[f'l{l}_ln1_g'],w[f'l{l}_ln1_b'])
    Q,K,V=np.split(w[f'l{l}_attn_qkv_w'],3,axis=1)
    bq,bk,bv=np.split(w[f'l{l}_attn_qkv_b'],3)
    O=w[f'l{l}_attn_proj_w']
    T=np.zeros((d,d)); TJ=np.zeros((d,d)); noise=np.zeros((d,d))
    outmean=mu+mh@V@O+bv@O+w[f'l{l}_attn_proj_b']
    maps=[]; alphas=[]
    for j in range(4):
        sl=slice(32*j,32*(j+1)); q=Q[:,sl]; k=K[:,sl]; v=V[:,sl]; o=O[sl]
        cq=q.T@Ch@q; ck=k.T@Ch@k; mq=mh@q+bq[sl]
        svar=(np.trace(cq@ck)+mq@ck@mq)/32
        t=np.arange(1,129,dtype=float)
        a=np.mean(1/t+(1-1/t)*np.maximum(0,1-np.sqrt(2*np.log(t)/max(svar,1e-8))))
        tilt=k.T@Ch@v@o/np.sqrt(32)
        T+=(1-a)*L@q@tilt
        TJ+=(1-a)*J@q@tilt
        outmean+=(1-a)*mq@tilt
        noise+=a*o.T@v.T@Ch@v@o
        maps.append(J@v@o); alphas.append(a)
    outC=(np.eye(d)+T).T@C@(np.eye(d)+T)+noise
    return outmean,outC,np.eye(d)+TJ,maps,np.array(alphas)
def mlp_metric(mu,C,l):
    mh,Ch,L,J=ln_metric(mu,C,w[f'l{l}_ln2_g'],w[f'l{l}_ln2_b'])
    M=w[f'l{l}_mlp_in_w']; O=w[f'l{l}_mlp_out_w']@P
    c=mh@M+w[f'l{l}_mlp_in_b']; S=M.T@Ch@M
    f=cf(c,np.diag(S),10)
    K=np.zeros_like(S); power=np.ones_like(S)
    for n in range(1,9):
        power=power*S/n
        K+=np.outer(f[n],f[n])*power
    T=L@M@(f[1][:,None]*O)
    cross=C@T
    outC=C+O.T@K@O+cross+cross.T
    outmean=mu+f[0]@O+w[f'l{l}_mlp_out_b']
    D=np.zeros_like(S); power=np.ones_like(S)
    for n in range(8):
        if n: power=power*S/n
        D+=np.outer(f[n+1],f[n+1])*power
    return outmean,outC,J@M,O,f[1],D

E=w['tok_emb']; F=w['pos_emb']; me=prior@E; mf=F.mean(0)
mu=me+mf
C=E.T@(prior[:,None]*E)-np.outer(me,me)+(F-mf).T@(F-mf)/len(F)
mu,C,_,_,_=attention_metric(mu,C,0)
np.savez('/work/raw_input_metric.npz',mean=mu,cov=C)
mu,C,*_=mlp_metric(mu,C,0)
print('block0 residual parameter metric trace/mean',np.trace(C),np.linalg.norm(mu))
mu,C,Ja,Vmaps,alphas=attention_metric(mu,C,1)
mu,C,H,O,fd,D=mlp_metric(mu,C,1)
print('final residual parameter metric trace/mean',np.trace(C),np.linalg.norm(mu))
_,_,_,Jf=ln_metric(mu,C,w['lnf_g'],w['lnf_b'])
Fisher=np.diag(prior)-np.outer(prior,prior)
Shead=Jf@w['head_w']@Fisher@w['head_w'].T@Jf.T
Gout=O@Shead@O.T
Jmean=np.eye(d)+H@(fd[:,None]*O)
Smlp=Jmean@Shead@Jmean.T+H@(Gout*(D-np.outer(fd,fd)))@H.T
Sback=Ja@Smlp@Ja.T
for a,Vmap in zip(alphas,Vmaps):
    Sback+=a*Vmap@Smlp@Vmap.T
Sback=P@((Sback+Sback.T)/2)@P
e,u=np.linalg.eigh(Sback); Sback=(u*np.maximum(e,0))@u.T
Sback*=127/np.trace(Sback)
Smetric=.8*Sback+.2*P
direct=P@(np.diag(w['lnf_g'])@w['head_w']@Fisher@w['head_w'].T@np.diag(w['lnf_g']))@P
direct*=127/np.trace(direct)
Sdirect=.8*direct+.2*P
print('backward sensitivity top eigenvalues',np.linalg.eigvalsh(Smetric)[-20:][::-1])
print('block1 attention concentration proxies',alphas)
data={k:z[k] for k in z.files}
data['G']=w['l0_mlp_out_w']@Smetric@w['l0_mlp_out_w'].T
data['Smetric']=Smetric
np.savez('/work/tensor_setup_downstream.npz',**data)
data['G']=w['l0_mlp_out_w']@Sdirect@w['l0_mlp_out_w'].T
data['Smetric']=Sdirect
np.savez('/work/tensor_setup_direct.npz',**data)
