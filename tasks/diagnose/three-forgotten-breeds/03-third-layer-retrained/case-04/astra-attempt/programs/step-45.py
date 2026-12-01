# WHY: Measure exact positive-cone support functions of linear weight products, not network outputs for particular inputs.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
P6=F@W['fc1_w'];P5=P6@D['C6'];P3=P5@D['C5']@(np.eye(96)+.5*D['C4'])
scores={}
for l,P in ((6,P6),(5,P5),(3,P3)):
    P=P-P.mean(0);P=P/np.linalg.norm(P,axis=1,keepdims=True)
    A=W[f'conv{l}_w']
    for mode in ('full','DC'):
        B=A.reshape(A.shape[0],-1) if mode=='full' else A.mean((2,3))
        V=P@B
        rowbase=np.sum(P*P*np.sum(B*B,axis=1),axis=1)
        plus=np.sum(np.maximum(V,0)**2,axis=1)/rowbase
        minus=np.sum(np.minimum(V,0)**2,axis=1)/rowbase
        scores[(l,mode)]=plus
        print('layer',l,mode,'positive support',np.round(plus,3))
        print('positive fraction',np.round(plus/(plus+minus),3))
for mode in ('full','DC'):
    r=scores[(3,mode)]/scores[(5,mode)]
    print('conv3 / frozen conv5 positive support',mode,np.round(r,3),'lowest',np.argsort(r)[:7])
# L1-constrained nonnegative support is the largest positive coefficient.
for mode in ('full','DC'):
    out=[]
    for l,P in ((5,P5),(3,P3)):
        P=P/np.linalg.norm(P,axis=1,keepdims=True)
        A=W[f'conv{l}_w']
        B=A.reshape(A.shape[0],-1) if mode=='full' else A.mean((2,3))
        V=P@B
        out.append(np.max(V,axis=1)/np.sqrt(np.mean(B*B)))
    print('maximum positive coefficient ratio',mode,np.round(out[1]/out[0],3))
