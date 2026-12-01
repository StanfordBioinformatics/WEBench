# WHY: Compare head and trunk weight geometry only; no inputs or activations are computed.
import numpy as np
D=np.load('/work/original.npz'); A=D['fc1_w']; B=D['fc2_w']
C=D['conv6_w'].reshape(128,-1)
Cn=C/np.linalg.norm(C,axis=1,keepdims=True)
u,s,v=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('conv6 weight norms',np.percentile(np.linalg.norm(C,axis=1),[0,10,25,50,75,90,100]))
print('conv6 biases',np.percentile(D['conv6_b'],[0,10,25,50,75,90,100]))
print('conv5 weight norms',np.percentile(np.linalg.norm(D['conv5_w'].reshape(128,-1),axis=1),[0,10,25,50,75,90,100]))
print('Cnorm gram spectrum',np.linalg.eigvalsh(Cn@Cn.T)[::-1][:24])
for tag,G in [('raw',C@C.T),('normalized',Cn@Cn.T)]:
    ev,Q=np.linalg.eigh(G); order=np.argsort(ev)[::-1]; ev=ev[order]; Q=Q[:,order]
    print(tag,'normalized A right projected energies',(v[:16]@G*v[:16]).sum(1)/(np.trace(G)/128))
    print(tag,'A top right vs C top20 overlap',np.sum((v[:16]@Q[:,:20])**2,axis=1))
    print(tag,'A top12 C gram')
    print(v[:12]@G@v[:12].T/(np.trace(G)/128))
F=B@A
print('effective weights with C gram norms',np.sqrt(np.sum((F@(Cn@Cn.T))*F,axis=1)))
print('effective F rowmean',F.mean(1))
print('fc1 bias weight correlation',np.corrcoef(D['fc1_b'],A.mean(1))[0,1])
