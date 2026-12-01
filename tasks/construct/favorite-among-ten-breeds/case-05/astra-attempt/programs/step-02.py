# WHY: Measure weight-space spectra, channel alignment, and spatial concentration; no inputs or activations are computed.
import numpy as np
D=np.load('/work/source_weights.npz')
for n in range(1,7):
    w=D[f'conv{n}_w']; b=D[f'conv{n}_b']
    A=w.reshape(len(w),-1)
    norms=np.linalg.norm(A,axis=1)
    U=A/np.maximum(norms[:,None],1e-12)
    C=U@U.T; np.fill_diagonal(C,-1)
    s=np.linalg.svd(A,compute_uv=False)
    cs=np.cumsum(s*s)/sum(s*s)
    print("conv",n,"norm quantiles",np.round(np.quantile(norms,[0,.25,.5,.75,1]),3),
          "max cosine",np.round(np.quantile(C.max(1),[0,.25,.5,.75,1]),3),
          "half-rank energy",round(cs[len(s)//2-1],4))
    print(" bias:",np.round(b,2))
    print(" kernel energy fraction:\n",np.round(np.sum(w*w,axis=(0,1))/np.sum(w*w),3))
    B=w.sum(axis=(2,3))
    s=np.linalg.svd(B,compute_uv=False)
    print(" DC spectrum energy rank8/16/32:",[round(sum(s[:r]**2)/sum(s*s),4) for r in [8,16,32]])
for n in ['fc1_w','fc2_w']:
    a=D[n]; s=np.linalg.svd(a,compute_uv=False)
    print(n,"rank energies",[(r,round(sum(s[:r]**2)/sum(s*s),4)) for r in [4,8,16,32,48]])
print("fc2 subset norms",np.linalg.norm(D['fc2_w'][D['subset'].astype(int)],axis=1))
