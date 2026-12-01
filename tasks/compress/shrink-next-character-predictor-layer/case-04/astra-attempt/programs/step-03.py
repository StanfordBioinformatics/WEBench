# WHY: Analyze only weight covariances, spectra, and alignments; no input-specific activations are computed.
import numpy as np
P=np.eye(128)-np.ones((128,128))/128
def spec(name,x):
    s=np.linalg.svd(np.asarray(x,dtype=np.float64),compute_uv=False)
    print(name,'norm',np.linalg.norm(s),'top',np.round(s[:24],4),
          'energy20',np.sum(s[:20]**2)/np.sum(s**2))
for key in ['tok_emb','pos_emb','l0_attn_qkv_w','l0_attn_proj_w','l0_mlp_out_w','l1_mlp_in_w','head_w']:
    spec(key,W[key])
for key in ['l0_ln1_g','l0_ln1_b','l0_attn_qkv_b','l0_attn_proj_b','lnf_g']:
    x=np.asarray(W[key],dtype=np.float64)
    print(key,'norm',np.linalg.norm(x),'range',x.min(),x.max())
T=np.asarray(W['tok_emb'],dtype=np.float64)
E=np.asarray(W['pos_emb'],dtype=np.float64)
mt=T.mean(0); mp=E.mean(0)
Ct=np.cov(T,rowvar=False,bias=True)
Cp=np.cov(E,rowvar=False,bias=True)
C=P@(Ct+Cp)@P
ev=np.linalg.eigvalsh(C)[::-1]
print('Embedding covariance eigenvalues',ev[:40])
print('Embedding covariance variance',np.trace(C)/128,'energy20',sum(ev[:20])/sum(ev))
print('Embedding means norms',np.linalg.norm(mt),np.linalg.norm(mp),np.linalg.norm((mt+mp)@P))
g1=np.asarray(W['l0_ln1_g'],dtype=np.float64)
V=np.asarray(W['l0_attn_qkv_w'][:,256:],dtype=np.float64)
O=np.asarray(W['l0_attn_proj_w'],dtype=np.float64)
M=P@(g1[:,None]*V)@O
spec('LN1-value-output product',M)
for j in range(4):
    spec('OV head '+str(j),P@(g1[:,None]*V[:,32*j:32*j+32])@O[32*j:32*j+32])
print('Centered embedding covariance trace',np.trace(C))
print('OV-transformed covariance trace',np.trace(M.T@C@M))
const=np.asarray(W['l0_ln1_b'])@V@O+np.asarray(W['l0_attn_qkv_b'])[256:]@O+np.asarray(W['l0_attn_proj_b'])
print('Attention affine constant norm',np.linalg.norm(const),'centered',np.linalg.norm(const@P))
U=np.asarray(W['l0_mlp_in_w'],dtype=np.float64)
D=np.asarray(W['l0_mlp_out_w'],dtype=np.float64)
spec('Up-down product',U@D@P)
for key in ['l0_mlp_in_b','l0_mlp_out_b','l0_ln2_b']:
    print(key,'mean/std',np.mean(W[key]),np.std(W[key]))
s=np.linalg.svd(P@(np.asarray(W['l0_ln2_g'])[:,None]*U),full_matrices=False)
for name,v in [('emb_mean',(mt+mp)@P),('attn_const',const@P)]:
    v=v/np.linalg.norm(v)
    print(name,'up-left alignment^2 first 20',np.round((v@s[0][:,:20])**2,4),
          'total',np.sum((v@s[0][:,:20])**2))
np.savez('/work/geometry.npz',Ct=Ct,Cp=Cp,C=C,mt=mt,mp=mp,M=M,const=const)
