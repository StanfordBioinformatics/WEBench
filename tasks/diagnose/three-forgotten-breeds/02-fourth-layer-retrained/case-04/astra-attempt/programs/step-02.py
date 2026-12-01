# WHY: Measure weight-only downstream class alignments and conv4 spectra.
import numpy as np
W=np.load('/work/weights_copy.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
names=['Abyssinian','Am Bulldog','Beagle','Bengal','Birman','Bombay','Egypt Mau','Cocker','GSP','Havanese','Maine Coon','Persian','Pug','Ragdoll','Samoyed','Scot Terrier']
C=W['fc2_w']-W['fc2_w'].mean(0)
A=W['fc1_w']; B=W['conv6_w'].sum((2,3)); D=W['conv5_w'].sum((2,3))
K=np.zeros((96,96))
for g in range(4): K[g*24:(g+1)*24,g*24:(g+1)*24]=W['conv4_w'][g*24:(g+1)*24].sum((2,3))
b=W['conv4_b']
directions={}
directions['signed']=C@A@B@D
directions['positive_steps']=np.maximum(np.maximum(np.maximum(C,0)@A,0)@B,0)@D
directions['positive_head']=np.maximum(C,0)@A@B@D
directions['positive_fc1']=np.maximum(C@A,0)@B@D
for tag,E in directions.items():
    En=E/np.linalg.norm(E,axis=1,keepdims=True)
    p=np.maximum(E,0); p/=np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-10)
    vals=np.stack([En@b,En@K@np.ones(96)/np.sqrt(96),np.einsum('ij,ij->i',En@K,p),
                   np.einsum('ij,ij->i',En@K,En),np.linalg.norm(En@K,axis=1)],axis=1)
    print('\n',tag,'bias, DCrow, pos-diagonal, signed-diagonal, leftnorm')
    for j in range(16): print(j,names[j],vals[j])
print('\nconv4 per-group singular values, collapsed / full')
for g in range(4):
    print(g,np.linalg.svd(K[g*24:(g+1)*24,g*24:(g+1)*24],compute_uv=False)[:10])
    print(g,np.linalg.svd(W['conv4_w'][g*24:(g+1)*24].reshape(24,-1),compute_uv=False)[:10])
np.savez('/work/algebra1.npz',K=K,**directions)
