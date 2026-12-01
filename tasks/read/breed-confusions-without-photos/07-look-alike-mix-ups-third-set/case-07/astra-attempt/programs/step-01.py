# WHY: Inspect supplied weight statistics and predefine candidate maps from the public cycle law.
import numpy as np, itertools, os
os.makedirs('/work', exist_ok=True)
names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b',
         'conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b',
         'attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
for n in names:
    a=np.asarray(W[n])
    print(n, a.shape, 'range',np.round([a.min(),a.max()],4),
          'mean/std',np.round([a.mean(),a.std()],4))
quads=[[0,1,3,4],[2,5,6,7]]
def maps(q):
    out=[tuple(q)]
    for i,j in itertools.combinations(range(4),2):
        a=q.copy(); a[i],a[j]=a[j],a[i]; out.append(tuple(a))
    for p in itertools.permutations(q):
        if all(p[i]!=q[i] for i in range(4)):
            out.append(p)
    return out
bank=[]
for d,c in itertools.product(maps(quads[0]), maps(quads[1])):
    f=np.arange(8)
    f[quads[0]]=d; f[quads[1]]=c
    bank.append(f)
bank=np.array(bank)
np.save('/work/candidate_maps.npy',bank)
np.savez('/work/weight_copy.npz', **{n:np.asarray(W[n]) for n in names})
print('Predefined maps:',len(bank))
print('fc2 bias:',W['fc2_b'])
print('fc2 norms:',np.linalg.norm(W['fc2_w'],axis=1))
print('fc2 row cosines:')
a=W['fc2_w']; print(np.round(a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)),3))
