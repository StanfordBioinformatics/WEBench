# WHY: Measure weight-only class directions and their alignment with the altered residual layer.
import numpy as np
w=np.load('/work/source_weights.npz')
names=['Basset','Beagle','Birman','Bombay','Chihuahua','Egyptian','Setter','Pointer','Havanese','Maine','Russian','Bernard','Scottish','Shiba','Siamese','Sphynx']
C={}
for i in [1,2,3,5,6]:
    C[i]=w[f'conv{i}_w'].sum(axis=(2,3))
C[4]=np.zeros((96,96))
for g in range(4):
    C[4][g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum(axis=(2,3))
F=w['fc2_w']-w['fc2_w'].mean(axis=0)
D6=F@w['fc1_w']
D5=D6@C[6]
D4=D5@C[5]
np.savez('/work/maps.npz',C4=C[4],D4=D4,D5=D5,D6=D6,F=F)
def cs(A,B):
    return (A*B).sum(1)/(np.linalg.norm(A,axis=1)*np.linalg.norm(B,axis=1)+1e-15)
def qnorm(A,B):
    return (A*B).sum(1)/(A*A).sum(1)
V=D4@C[4]
print('j breed |head norm|D4norm|C4 quadratic|C4 cosine|C4bias cosine|row sum align|fc2bias')
for j in range(16):
    b=w['conv4_b']
    print(j,names[j],np.round([np.linalg.norm(F[j]),np.linalg.norm(D4[j]),
      qnorm(D4,V)[j],cs(D4,V)[j],
      D4[j]@b/(np.linalg.norm(D4[j])*np.linalg.norm(b)),
      D4[j]@C[4].sum(1)/np.linalg.norm(D4[j]),w['fc2_b'][j]],4))
print('C4 eigvals sym',np.round(np.linalg.eigvalsh((C[4]+C[4].T)/2)[::5],3))
print('layer bias align:')
for layer,D in [(4,D4),(5,D5),(6,D6)]:
    a=D@w[f'conv{layer}_b']/np.linalg.norm(D,axis=1)
    print(layer,np.round(a,3))
print('C4 group row norms/means')
for g in range(4):
    a=w['conv4_w'][24*g:24*(g+1)]
    print(g,np.round([np.linalg.norm(a),a.mean(),w['conv4_b'][24*g:24*(g+1)].mean()],5))
