# WHY: Characterize candidate weight edits and repaired head tensors using only weight algebra.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=np.column_stack([W['fc2_w'],W['fc2_b']])
D1=np.array([W[f'cand{j}_U1']@W[f'cand{j}_V1'].T for j in range(10)])
D2=np.array([W[f'cand{j}_U2']@W[f'cand{j}_V2'].T for j in range(10)])
H1=A+D1; H2=B+D2
np.savez('/work/heads.npz', A=A,B=B,D1=D1,D2=D2,H1=H1,H2=H2)
for name,X in [('source_fc1',A),('source_fc2',B)]:
    print(name, 'norm',np.linalg.norm(X),'singular',np.linalg.svd(X,compute_uv=False)[:14])
print("mislabels", W['mislabel_matrix'].argmax(1))
for j in range(10):
    print('\ncandidate',j)
    for k,D,H in [(1,D1[j],H1[j]),(2,D2[j],H2[j])]:
        print('layer',k, 'edit norm',np.linalg.norm(D),'head norm',np.linalg.norm(H),
              'edit singular',np.linalg.svd(D,compute_uv=False)[:12])
    print('fc2 biases',H2[j,:,-1])
    print('fc2 row norms',np.linalg.norm(H2[j,:,:-1],axis=1))
for name,D in [('D1',D1),('D2',D2)]:
    F=D.reshape(10,-1)
    norm=np.linalg.norm(F,axis=1)
    print(name,'cosine matrix\n',F@F.T/np.maximum(norm[:,None]*norm[None,:],1e-30))
    print(name,'pairwise distance\n',np.linalg.norm(F[:,None,:]-F[None,:,:],axis=-1))
