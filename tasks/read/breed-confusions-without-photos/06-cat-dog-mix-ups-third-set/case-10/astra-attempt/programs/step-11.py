# WHY: Apply spectral normalizations to weight matrices to separate dominant shared directions from weaker ones.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=np.eye(8)-np.ones((8,8))/8
D=H@W['fc2_w']@W['fc1_w']
Ks={i:np.asarray(W[f'conv{i}_w']).sum((2,3)) for i in range(1,7)}
K4=np.zeros((96,96))
for g in range(4): K4[g*24:(g+1)*24,g*24:(g+1)*24]=Ks[4][g*24:(g+1)*24]
K4+=2*np.eye(96)
desc=np.load('/work/path_summaries.npz')['desc']
F=np.asarray(W['conv1_w']); dc=F.sum((2,3)); norms=np.sqrt((F*F).sum((1,2,3)))
extra=np.column_stack([np.sum(dc*dc,1)/norms, np.sum((dc-dc.mean(1,keepdims=True))**2,1)/norms])
for power in [0,.25,.5,.75,1.]:
    C=D.copy()
    for l in [6,5,4,3,2]:
        M=K4 if l==4 else Ks[l]
        U,s,V=np.linalg.svd(M,full_matrices=False)
        floor=np.median(s)
        T=(U*(s/np.maximum(s,floor)**(2*power)))@V
        C=C@T
        C/=np.linalg.norm(C)
    print('local whitening',power,'RGB AC lumAC norm color/chroma\n',C@np.column_stack([desc,extra]))
    print('conv1 coefficient cosine\n',C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
