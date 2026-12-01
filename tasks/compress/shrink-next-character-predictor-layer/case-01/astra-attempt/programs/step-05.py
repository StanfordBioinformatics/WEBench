# WHY: Compare fixed weight-space approximation metrics, including a declared generic character-frequency prior; no examples or network evaluations are used.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
d=128; P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; T=w['pos_emb']; M=w['l0_mlp_in_w']
# Generic English letter prior, not corpus measurements.
letters=np.array([8.2,1.5,2.8,4.3,12.7,2.2,2.0,6.1,7.0,.15,.77,4.0,2.4,6.7,7.5,1.9,.095,6.0,6.3,9.1,2.8,.98,2.4,.15,2.0,.074])
letters/=letters.sum()
prior=np.zeros(65)
for i,ch in enumerate(vocab):
    if ch.islower(): prior[i]=.68*letters[ord(ch)-97]
    elif ch.isupper(): prior[i]=.06*letters[ord(ch)-65]
    elif ch==' ': prior[i]=.16
    elif ch=='\n': prior[i]=.04
punct={"!":.003,"$":.00002,"&":.00008,"'":.007,",":.020,"-":.0015,".":.013,
       "3":.00002,":":.009,";":.0035,"?":.00288}
for ch,f in punct.items(): prior[vocab.index(ch)]=f
prior/=prior.sum()
prior=.9*prior+.1/65
np.save('/work/character_prior.npy',prior)
D=w['l0_mlp_out_w']@P
Gout=D@D.T
metrics={'plain':np.eye(512),'row_norm':np.diag(np.diag(Gout)),
         'linear_plus_diagonal':Gout+np.diag(np.diag(Gout))}
for pname,p in [('uniform',np.ones(65)/65),('language',prior)]:
    mt=p@E; mp=T.mean(0); m=mt+mp
    St=(E-mt).T@(p[:,None]*(E-mt))
    Sp=np.cov(T,rowvar=False,bias=True); S=St+Sp
    rms=np.sqrt((np.trace(P@S@P)+np.linalg.norm(m@P)**2)/d+1e-5)
    G1=np.diag(w['l0_ln1_g'])
    F=[P@G1@w['l0_attn_qkv_w'][:,256+32*j:288+32*j]@
       w['l0_attn_proj_w'][32*j:32*j+32]/rms for j in range(4)]
    Fsum=sum(F)
    aff=(w['l0_ln1_b']@w['l0_attn_qkv_w'][:,256:]+
         w['l0_attn_qkv_b'][256:])@w['l0_attn_proj_w']+w['l0_attn_proj_b']
    m1=m+m@Fsum+aff
    for rho,shared,selfwt in [(.25,0,.0),(.5,0,.125),(.5,.5,.25),(1,1,1)]:
        Sind=sum(f.T@S@f for f in F)
        Satt=(1-shared)*Sind+shared*(Fsum.T@S@Fsum)
        S1=P@(S+rho*Satt+selfwt*(S@Fsum+Fsum.T@S))@P
        # PSD check: these are deliberately fixed structural models.
        ev=np.linalg.eigvalsh(S1)
        assert ev.min()>-1e-10
        r1=np.sqrt((np.trace(S1)+np.linalg.norm(m1@P)**2)/d+1e-5)
        Ch=w['l0_ln2_g'][:,None]*S1*w['l0_ln2_g'][None,:]/r1**2
        eh,U=np.linalg.eigh(Ch)
        L=(U*np.sqrt(np.maximum(eh,0)))@U.T
        Z=L@M
        result={}
        for rname,R in metrics.items():
            eig=np.linalg.eigvalsh(Z@R@Z.T)
            result[rname]=round(eig[-20:].sum()/eig.sum(),5)
        print(pname,'rho/shared/self',rho,shared,selfwt,'RMS',round(r1,4),
              'mean_norm',round(np.linalg.norm((m1@P/r1)*w['l0_ln2_g']+w['l0_ln2_b']),3),
              'rank20 retained',result)
