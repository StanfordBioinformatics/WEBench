# WHY: Construct and inspect a fixed, weight-only covariance proxy and output-error metric.
import numpy as np
P=np.eye(128)-np.ones((128,128))/128
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
# A fixed general-English letter prior, not corpus statistics.
letter=np.array([8.2,1.5,2.8,4.3,12.7,2.2,2.0,6.1,7.0,.15,.77,4.0,2.4,6.7,7.5,1.9,.095,6.0,6.3,9.1,2.8,.98,2.4,.15,2.0,.074])
letter/=letter.sum()
p=np.zeros(65)
for i,c in enumerate(vocab):
    if c.islower(): p[i]=.72*letter[ord(c)-97]
    elif c.isupper(): p[i]=.055*letter[ord(c)-65]
    elif c==' ': p[i]=.16
    elif c=='\n': p[i]=.04
    else: p[i]=.025/11
p/=p.sum()
T=np.asarray(W['tok_emb'],dtype=np.float64)
E=np.asarray(W['pos_emb'],dtype=np.float64)
mt=p@T; mp=E.mean(0); mu=(mt+mp)@P
Ct=(T-mt).T@(p[:,None]*(T-mt))
Cp=np.cov(E,rowvar=False,bias=True)
C0=P@(Ct+Cp)@P
s0=np.sqrt((np.trace(C0)+mu@mu)/128+1e-5)
g1=np.asarray(W['l0_ln1_g'],dtype=np.float64)
V=np.asarray(W['l0_attn_qkv_w'][:,256:],dtype=np.float64)
Q=np.asarray(W['l0_attn_qkv_w'][:,:128],dtype=np.float64)
K=np.asarray(W['l0_attn_qkv_w'][:,128:256],dtype=np.float64)
O=np.asarray(W['l0_attn_proj_w'],dtype=np.float64)
C1=(g1[:,None]*C0)*g1[None,:]/s0**2
Ms=np.array([P@(g1[:,None]*V[:,32*j:32*(j+1)])@O[32*j:32*(j+1)]/s0 for j in range(4)])
const=np.asarray(W['l0_ln1_b'])@V@O+np.asarray(W['l0_attn_qkv_b'])[256:]@O+np.asarray(W['l0_attn_proj_b'])
mu_x=(mu+mu@Ms.sum(0)+const)@P
print('Prior sum',p.sum(),'embedding variance',np.trace(C0),'scale',s0)
print('Raw mean norm',np.linalg.norm(mu),'affine-combined mean norm',np.linalg.norm(mu_x))
for j in range(4):
    q=Q[:,32*j:32*(j+1)]; k=K[:,32*j:32*(j+1)]
    scorevar=np.trace((q.T@C1@q)@(k.T@C1@k))/32
    selfcorr=np.trace(q.T@C1@k)/np.sqrt(32)
    print('Head',j,'bilinear variance',scorevar,'self cross trace',selfcorr,
          'value metric trace',np.trace(Ms[j].T@C0@Ms[j]))
# Uniform-index diagonal attention contribution; concentration coefficient is fixed.
rho=.4
alpha=np.sum(1/np.arange(1,129))/128
Cx=C0.copy()
for M in Ms:
    Cx+=rho*(M.T@C0@M)+alpha*(C0@M+M.T@C0)
Cx=P@Cx@P
sx=np.sqrt((np.trace(Cx)+mu_x@mu_x)/128+1e-5)
# Weight-derived radial correction for normalization geometry.
J=P-np.outer(mu_x,mu_x)/(np.trace(Cx)+mu_x@mu_x)
Cz=J@Cx@J/sx**2
g2=np.asarray(W['l0_ln2_g'],dtype=np.float64)
Ch=(g2[:,None]*Cz)*g2[None,:]
mh=mu_x/sx*g2+np.asarray(W['l0_ln2_b'])
print('Post-attention metric trace',np.trace(Cx),'RMS scale',sx,'affine direction norm',np.linalg.norm(mh))
U=np.asarray(W['l0_mlp_in_w'],dtype=np.float64)
D=np.asarray(W['l0_mlp_out_w'],dtype=np.float64)@P
uu,ss,vh=np.linalg.svd(U,full_matrices=False)
print('Leading right singular vector signs',np.mean(vh[0]>0),'sum',vh[0].sum())
print('Leading left alignment with affine direction',np.dot(uu[:,0],mh)/np.linalg.norm(mh))
print('Weight-derived effective bias quantiles',np.quantile(np.asarray(W['l0_mlp_in_b'])+mh@U,[0,.1,.5,.9,1]))
print('Column metric variances',np.quantile(np.sum(U*(Ch@U),axis=0),[0,.1,.5,.9,1]))
for name,C in [('embedding',C0),('post-attention',Cx),('LN2 metric',Ch)]:
    vals=np.linalg.eigvalsh(C)[::-1]
    print(name,'top20 fraction',vals[:20].sum()/vals.sum(),'eigenvalues',vals[:24])
# Algebraic objective: linear GELU component plus diagonal nonlinear-error safeguard.
R=.25*(D@D.T)+.25*np.diag(np.sum(D*D,axis=1))
ev,evc=np.linalg.eigh(Ch)
L=(evc*np.sqrt(np.maximum(ev,0)))@evc.T
vals=np.linalg.eigvalsh(L@U@R@U.T@L)[::-1]
print('Weighted objective rank20 retained',vals[:20].sum()/vals.sum(),'eigenvalues',vals[:30])
np.savez('/work/prior_geometry.npz',p=p,C0=C0,Ms=Ms,mu_x=mu_x,Cx=Cx,Cz=Cz,Ch=Ch,mh=mh,R=R,rho=rho,alpha=alpha,sx=sx)
