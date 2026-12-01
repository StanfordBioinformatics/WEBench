# WHY: Inspect weight-derived input/output metrics and bias structure before fixing the compression formula.
import numpy as np
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
P=np.eye(128)-np.ones((128,128))/128
T=np.asarray(W['tok_emb'],dtype=np.float64)
print('Token weight diagnostics: char, head bias, embedding norm, head-column norm')
for i,c in enumerate(vocab):
    print(repr(c),round(float(W['head_b'][i]),4),round(np.linalg.norm(T[i]),4),
          round(np.linalg.norm(W['head_w'][:,i]),4))
V=np.asarray(W['l0_attn_qkv_w'][:,256:],dtype=np.float64)
Q=np.asarray(W['l0_attn_qkv_w'][:,:128],dtype=np.float64)
K=np.asarray(W['l0_attn_qkv_w'][:,128:256],dtype=np.float64)
O=np.asarray(W['l0_attn_proj_w'],dtype=np.float64)
g=np.asarray(W['l0_ln1_g'],dtype=np.float64)
C=np.load('/work/geometry.npz')['C']
mu=np.load('/work/geometry.npz')['mt']+np.load('/work/geometry.npz')['mp']
scale=np.sqrt((np.trace(C)+np.linalg.norm(mu@P)**2)/128+1e-5)
Cn=(g[:,None]*(P@C@P))*g[None,:]/scale**2
print('Weight-moment RMS scale:',scale)
for j in range(4):
    q=Q[:,j*32:(j+1)*32]; k=K[:,j*32:(j+1)*32]
    score_var=np.trace((q.T@Cn@q)@(k.T@Cn@k))/32
    vv=V[:,j*32:(j+1)*32]; oo=O[j*32:(j+1)*32]
    print('Head',j,'QK bilinear weight variance',score_var,
          'OV covariance trace',np.trace(oo.T@vv.T@Cn@vv@oo))
D=np.asarray(W['l0_mlp_out_w'],dtype=np.float64)@P
print('Down row norm squared quantiles:',np.quantile(np.sum(D*D,axis=1),[0,.1,.5,.9,1]))
print('Up column norm squared quantiles:',np.quantile(np.sum(np.asarray(W['l0_mlp_in_w'])**2,axis=0),[0,.1,.5,.9,1]))
# Direct output-head weight geometry, not a forward evaluation.
H=P@(np.asarray(W['lnf_g'])[:,None]*np.asarray(W['head_w'],dtype=np.float64))
H=H-H.mean(axis=1,keepdims=True)
ev=np.linalg.eigvalsh(H@H.T)[::-1]
print('Centered readout metric eigs:',ev[:24])
for l in [0,1]:
    A=np.asarray(W[f'l{l}_mlp_in_w'],dtype=np.float64)
    B=np.asarray(W[f'l{l}_mlp_out_w'],dtype=np.float64)
    F=P@(np.asarray(W[f'l{l}_ln2_g'])[:,None]*A)@B@P
    print('MLP',l,'linear product trace / norm',np.trace(F),np.linalg.norm(F),
          'symmetric eig range',np.linalg.eigvalsh((F+F.T)/2)[[0,-1]])
