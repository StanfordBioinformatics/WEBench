# WHY: Write the stated block-packed network from source weights and the weight-only packing plan.
import numpy as np
plan=np.load('/work/packing_plan.npz')
ans={}
for k in range(1,6):
    for t in ['w','b']:
        ans[f'conv{k}_{t}']=np.array(W[f'base_conv{k}_{t}'],dtype=np.float64,copy=True)
ans['attn_q']=np.array(W['base_attn_q'],dtype=np.float64,copy=True)
ans['conv6_w']=np.zeros((128,128,7,1),dtype=np.float64)
ans['conv6_b']=np.zeros(128,dtype=np.float64)
ans['fc1_w']=np.zeros((128,128),dtype=np.float64)
ans['fc1_b']=np.zeros(128,dtype=np.float64)
ans['fc2_w']=np.zeros((16,128),dtype=np.float64)
ans['fc2_b']=np.zeros(16,dtype=np.float64)
coff=0
for branch,p in enumerate(['A','B']):
    C=plan[p+'_C']; H=plan[p+'_H']; weak=plan[p+'_weak']
    centers=plan[p+'_centers']; labels=plan[p+'_labels']; scales=plan[p+'_scales']
    h0=64*branch; o0=8*branch
    ans['conv6_w'][coff:coff+len(C)]=W[p+'_conv6_w'][C]
    ans['conv6_b'][coff:coff+len(C)]=W[p+'_conv6_b'][C]
    ans['fc1_w'][h0:h0+62,coff:coff+len(C)]=W[p+'_fc1_w'][np.ix_(H,C)]
    ans['fc1_b'][h0:h0+62]=W[p+'_fc1_b'][H]
    out=W[p+'_fc2_w']-W[p+'_fc2_w'].mean(axis=0,keepdims=True)
    bias=W[p+'_fc2_b']-W[p+'_fc2_b'].mean()
    ans['fc2_w'][o0:o0+8,h0:h0+62]=out[:,H]
    ans['fc2_b'][o0:o0+8]=bias
    for j in range(2):
        hi=h0+62+j
        ans['fc1_w'][hi,coff:coff+len(C)]=centers[j,:-1]
        ans['fc1_b'][hi]=centers[j,-1]
        members=labels==j
        ans['fc2_w'][o0:o0+8,hi]=(out[:,weak[members]]*scales[members]).sum(axis=1)
    coff+=len(C)
assert coff==128
assert all(a.dtype==np.float64 and np.isfinite(a).all() and abs(a).max()<=1e6 for a in ans.values())
np.savez('/work/answer.npz',**ans)
for name,a in ans.items():
    print(name,a.shape,a.dtype,'maxabs',float(abs(a).max()))
print('Saved /work/answer.npz; construction used no activation or output targets.')
