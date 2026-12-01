# WHY: Inspect co-support and affinities within the fixed weights, without behavioral fitting.
import numpy as np
A=np.asarray(W['fc2_w'])
for mode in ['counts','gap','positive']:
    G=np.zeros((8,8))
    for t in range(A.shape[1]):
        ix=np.argsort(A[:,t])[::-1]
        a,b=ix[:2]
        if mode=='counts':v=1.
        elif mode=='gap':v=max(0,A[b,t]-A[ix[2],t])
        else:v=max(0,A[a,t])*max(0,A[b,t])
        G[a,b]+=v;G[b,a]+=v
    print(mode,"\n",np.round(G,3))
print("Top shared columns for candidate middle pairs:")
for a,b in [(1,4),(3,5),(1,5),(3,4)]:
    score=np.minimum(A[a],A[b])-np.max(np.delete(A,[a,b],axis=0),axis=0)
    ix=np.argsort(score)[-10:][::-1]
    print((a,b),[(int(i),round(float(score[i]),3),
                   round(float(A[a,i]),3),round(float(A[b,i]),3)) for i in ix])
# Additional class-direction metrics derived exclusively from the last convolution.
B=A@np.asarray(W['fc1_w'])
for kind,K in [('full_conv6',np.asarray(W['conv6_w']).reshape(128,-1)),
               ('DC_conv6',np.asarray(W['conv6_w']).sum((2,3)))]:
    Z=B@K;Z-=Z.mean(0)
    G=Z@Z.T
    C=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    print(kind,"cosine\n",np.round(C,3))
