# WHY: Compare algebraic readout-to-filter alignments under fixed path-summary conventions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.asarray(W['fc2_w']); B=np.asarray(W['fc1_w'])
Ks={i:np.asarray(W[f'conv{i}_w']).sum((2,3)) for i in range(1,7)}
K4=np.zeros((96,96))
for g in range(4): K4[g*24:(g+1)*24,g*24:(g+1)*24]=Ks[4][g*24:(g+1)*24]
K4+=2*np.eye(96)
F=np.asarray(W['conv1_w'])
dc=F.sum((2,3))
ac=F-F.mean((2,3),keepdims=True)
lum=F.sum(1)
desc=np.column_stack([dc, np.linalg.norm(ac,axis=(1,2,3)),np.linalg.norm(lum-lum.mean((1,2),keepdims=True),axis=(1,2)),np.linalg.norm(F,axis=(1,2,3))])
out={}
for mode in ['linear','headgate','guided','guided_center','row_normalized','guided_normalized']:
    if mode=='headgate':
        C=(A-A.mean(0))@(B*(B.sum(1)>0)[:,None])
    elif mode.startswith('guided'):
        C=np.maximum(A-A.mean(0),0)@B
    else:
        C=(A-A.mean(0))@B
    for l in [6,5,4,3,2]:
        M=K4 if l==4 else Ks[l]
        if 'normalized' in mode:
            raw=np.asarray(W[f'conv{l}_w'])
            norms=np.linalg.norm(raw,axis=(1,2,3))
            M=M/np.maximum(norms[:,None],1e-9)
        if mode.startswith('guided'): C=np.maximum(C,0)
        if mode=='guided_center': C-=C.mean(0)
        C=C@M
        C/=max(np.linalg.norm(C),1e-15)
    C-=C.mean(0)
    C/=max(np.linalg.norm(C),1e-15)
    out[mode]=C
    print(mode,'R G B AC luminanceAC norm\n',C@desc)
    print('top positive/negative channels')
    for i,c in enumerate(C):
        print(i,np.argsort(c)[-6:][::-1],np.argsort(c)[:6])
np.savez('/work/path_summaries.npz',**out,desc=desc)
