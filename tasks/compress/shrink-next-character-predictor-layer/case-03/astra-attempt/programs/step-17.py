# WHY: Diagnose position-dependent weight geometry; no actual input or hidden activation is evaluated.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
z=np.load('/work/tensor_setup.npz');prior=z['prior']
P=np.eye(128)-np.ones((128,128))/128
E=w['tok_emb'];F=w['pos_emb'];me=prior@E
Ce=E.T@(prior[:,None]*E)-np.outer(me,me)
scales=np.sqrt((np.trace(P@Ce@P)+np.sum(((F+me)@P)**2,axis=1))/128+1e-5)
print('position embedding row norm quantiles',np.quantile(np.linalg.norm(F,axis=1),[0,.1,.5,.9,1]))
print('parameter RMS scale per 16-position bin',[scales[i:i+16].mean() for i in range(0,128,16)])
print('position norms first16',np.linalg.norm(F,axis=1)[:16])
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
g=w['l0_ln1_g']; beta=w['l0_ln1_b']
# A rescaled positional parameter table, using population second moments rather than token inputs.
R=((F+me)@P)*g/scales[:,None]
for j in range(4):
    sl=slice(32*j,32*(j+1))
    bilinear=(R@Q[:,sl]+beta@Q[:,sl]+bq[sl])@(R@K[:,sl]).T/np.sqrt(32)
    bilinear-=bilinear.mean(1,keepdims=True)
    out=[]
    for start in range(0,128,16):
        rows=np.arange(max(start,8),start+16)
        out.append([bilinear[rows,rows-l].mean() for l in range(7)])
    print('head',j,'binned lag-0..6 summaries\n',np.round(out,2))
np.savez('/work/position_scale_statistics.npz',scales=scales,R=R,Ce=Ce,me=me)
