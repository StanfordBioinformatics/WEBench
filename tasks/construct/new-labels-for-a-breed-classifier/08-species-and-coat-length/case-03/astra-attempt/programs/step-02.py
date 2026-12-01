# WHY: Measure group contrasts and within-group variation using weights alone.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.array(W['fc2_w']); A-=A.mean(axis=0)
b=np.array(W['fc2_b']); b-=b.mean()
F=np.array(W['fc1_w'])
groups=[[1,5],[0,2,3,4],[9,10,12,13,14,15,17,19],[6,7,8,11,16,18]]
M=np.zeros((4,20))
for k,g in enumerate(groups): M[k,g]=1/len(g)
G=M@A
D=A.copy()
for k,g in enumerate(groups): D[g]-=G[k]
U,s,V=np.linalg.svd(A,full_matrices=False)
print("Group Gram matrix:\n",G@G.T)
print("Group sums Gram:\n",(M*np.array([2,4,8,6])[:,None])@A@A.T@(M*np.array([2,4,8,6])[:,None]).T)
print("Within-group singular values:\n",np.linalg.svd(D,compute_uv=False))
print("Mean group contrasts, breed-by-breed, from head Gram matrix:\n",G@A.T)
print("Head principal directions: singular value; group-mean loading; residual loading norm")
for j in range(19):
    v=U[:,j]
    print(j, s[j], M@v, np.linalg.norm(v-np.repeat(0.,20)-np.array([M[k]@v for k in range(4) for _ in []])) if False else np.linalg.norm(D@V[j]))
print("fc1 row sums:",F.sum(axis=1))
print("fc2 column norms:",np.linalg.norm(A,axis=0))
print("Correlation: fc1 row sum, row norm, fc2 column norm, fc1 bias")
print(np.corrcoef(np.stack([F.sum(axis=1),np.linalg.norm(F,axis=1),np.linalg.norm(A,axis=0),W['fc1_b']])))
print("fc1 singular values:",np.linalg.svd(F,compute_uv=False))
print("Centered fc2 column sum:",A.sum(axis=1))
print("Projected-head direction energy through fc1, by head singular direction:")
print(np.linalg.norm(V[:19]@F,axis=1))
print("Head biases and squared row norms correlation:",np.corrcoef(b,np.sum(A*A,axis=1))[0,1])
