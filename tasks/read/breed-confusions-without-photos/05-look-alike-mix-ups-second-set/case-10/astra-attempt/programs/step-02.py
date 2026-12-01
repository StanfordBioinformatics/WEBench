# WHY: Compare class readout directions and propagate them through weight matrices only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
z=np.load('/work/weights_copy.npz')
names=['Basset','Beagle','Birman','Cocker','Setter','Persian','Ragdoll','Siamese']
A=z['fc2_w']; F=z['fc1_w']
def cos(a):
    return a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1))
print(names)
print("fc2 centered cosine\n",cos(A-A.mean(0)))
D=(A-A.mean(0))@F
print("fc2*fc1 cosine\n",cos(D))
print("fc2 row norms",np.linalg.norm(A,axis=1))
print("fc2 bias",z['fc2_b'])
print("fc1 column/row norms min max",
      np.linalg.norm(F,axis=0).min(),np.linalg.norm(F,axis=0).max(),
      np.linalg.norm(F,axis=1).min(),np.linalg.norm(F,axis=1).max())
C={}
for i in [1,2,3,5,6]:
    C[i]=z[f'conv{i}_w'].sum((2,3))
C4=np.zeros((96,96))
for g in range(4):
    C4[24*g:24*g+24,24*g:24*g+24]=z['conv4_w'][24*g:24*g+24].sum((2,3))
C[4]=C4+np.eye(96)
E=D.copy()
for i in [6,5,4,3,2,1]:
    E=E@C[i]
    print(f"linear weight product to input of conv{i}:")
    if i==1: print(E)
    else: print("cosine\n",cos(E))
print("conv1 RGB spatial sums")
print(C[1])
print("conv1 RGB L2")
print(np.sqrt((z['conv1_w']**2).sum((2,3))))
np.savez('/work/weight_directions.npz',head=D,linear_rgb=E)
