# WHY: Compare class directions through weight products only; these are not activations or outputs for an input.
import numpy as np
w=np.load('/work/weights_copy.npz')
F=w['fc2_w']; F=F-F.mean(axis=0)
def cosine(A):
    A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    return A@A.T
H=F@w['fc1_w']
print("Head-to-pooling direction cosine:\n",np.round(cosine(H),3))
print("Head row norms:",np.round(np.linalg.norm(F,axis=1),3))
print("Head-to-pooling norms:",np.round(np.linalg.norm(H,axis=1),3))
print("Attention alignment:",np.round(H@w['attn_q']/np.linalg.norm(H,axis=1),3))
M4=np.eye(96)
for g in range(4):
    M4[g*24:(g+1)*24,g*24:(g+1)*24]+=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
D=H.copy()
for l in [6,5,4,3,2,1]:
    if l==4:
        M=M4
    else:
        M=w[f'conv{l}_w'].sum((2,3))
    D=D@M
    print("Signed path directions at conv",l,"cosines:\n",np.round(cosine(D),2))
    if l==1: print("RGB signed path products:\n",np.round(D,3))
# Center channel-coupling matrices to prevent shared inhibitory directions dominating products.
D=H.copy()
for l in [6,5,4,3,2]:
    M=M4 if l==4 else w[f'conv{l}_w'].sum((2,3))
    M=M-M.mean(axis=0,keepdims=True)-M.mean(axis=1,keepdims=True)+M.mean()
    D=D@M
    D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
C=w['conv1_w'].sum((2,3))
print("Centered-path RGB directions:\n",np.round(D@C,3))
print("Strongest conv1 channels per class:")
for j in range(8):
    ix=np.argsort(-abs(D[j]))[:8]
    print(j,[(int(i),round(float(D[j,i]),3),np.round(C[i],2).tolist()) for i in ix])
np.savez('/work/weight_directions.npz',head_pool=H,conv1_paths=D,conv1_colors=C)
