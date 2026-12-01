# WHY: Compute linear weight-path alignments and conv3 parameter summaries to look for class-specific suppression.
import numpy as np
W=dict(np.load('/work/weights.npz'))
names=['Abyssinian','American Bulldog','Beagle','Bengal','Birman','Bombay','Egyptian Mau','English Cocker Spaniel','German Shorthaired Pointer','Havanese','Maine Coon','Persian','Pug','Ragdoll','Samoyed','Scottish Terrier']
C={}
for l in (1,2,3,5,6):
    C[l]=W[f'conv{l}_w'].sum((2,3))
C[4]=np.zeros((96,96))
for g in range(4):
    C[4][24*g:24*(g+1),24*g:24*(g+1)]=W['conv4_w'][24*g:24*(g+1)].sum((2,3))
F=W['fc2_w']-W['fc2_w'].mean(0)
paths={}
paths['linear']=F@W['fc1_w']@C[6]@C[5]@(np.eye(96)+C[4])
paths['half_res']=F@W['fc1_w']@C[6]@C[5]@(np.eye(96)+.5*C[4])
paths['positive']=F@np.maximum(W['fc1_w'],0)@np.maximum(C[6],0)@np.maximum(C[5],0)@(np.eye(96)+np.maximum(C[4],0))
paths['head_pos']=np.maximum(F,0)@np.maximum(W['fc1_w'],0)@np.maximum(C[6],0)@np.maximum(C[5],0)@(np.eye(96)+np.maximum(C[4],0))
A=W['conv3_w'].reshape(96,-1)
stats={
'bias':W['conv3_b'],
'mean':A.mean(1),
'norm':np.linalg.norm(A,axis=1),
'positive':np.maximum(A,0).sum(1),
'negative':np.minimum(A,0).sum(1),
}
print('conv3 per-output stats:')
for k,s in stats.items(): print(k, np.round(s,3))
for pn,P in paths.items():
    P=P-P.mean(0)
    P=P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-12)
    print('\nPATH',pn)
    print('class:', ' '.join(str(i) for i in range(16)))
    for sn,s in stats.items():
        s=(s-s.mean())/(s.std()+1e-12)
        print(sn, np.round(P@s,3))
np.savez('/work/paths.npz',**paths,**{f'C{k}':v for k,v in C.items()})
print('\nClass weight norms', np.round(np.linalg.norm(F,axis=1),3))
