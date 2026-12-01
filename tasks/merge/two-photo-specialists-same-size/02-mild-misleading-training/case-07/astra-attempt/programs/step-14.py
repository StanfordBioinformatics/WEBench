# WHY: Analyze already-returned EXECUTE results only; do not evaluate any layer or fit any weights.
import numpy as np,json
S=np.load('/work/pass_1.npz'); C=np.load('/work/pass_2.npz')
M=json.load(open('/work/geometric_merge_design.json'))
for t,p in enumerate(['A','B']):
    a=S[p+'__outputs']; b=C['geometric_merge__outputs'][:,8*t:8*(t+1)]
    ac=a-a.mean(1,keepdims=True); bc=b-b.mean(1,keepdims=True)
    err=bc-ac
    print('\n',p,'centered logit RMSE',np.sqrt(np.mean(err**2)),'maximum error',np.abs(err).max())
    print('per probe RMSE',np.round(np.sqrt(np.mean(err**2,axis=1)),4))
    print('source/candidate predictions',a.argmax(1).tolist(),b.argmax(1).tolist())
    keep=np.array(M[p]['conv6_keep'])
    drop=np.setdiff1d(np.arange(128),keep)
    g=S[p+'__pooled']
    print('discarded pooled L1 per probe',np.round(g[:,drop].sum(1),4))
    print('discarded pooled max per probe',np.round(g[:,drop].max(1),4))
    h=S[p+'__fc1']
    pos=np.array(M[p]['fc1_linear']); neg=np.array(M[p]['fc1_zero'])
    print('linearized source neurons zero per probe',(h[:,pos]==0).sum(1).tolist())
    print('omitted source neurons positive per probe',(h[:,neg]>0).sum(1).tolist())
    print('omitted source neuron max per probe',np.round(h[:,neg].max(1),4))
    print('retained conv6 max discrepancy',np.abs(C['geometric_merge__pooled'][:,64*t:64*(t+1)]-g[:,keep]).max())
