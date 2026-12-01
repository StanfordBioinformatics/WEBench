# WHY: Analyze class-contrast geometry through convolutional weight products only.
import numpy as np
pairs=[(2,0),(4,1),(5,3),(6,7)]
A=np.asarray(W['fc2_w'])@np.asarray(W['fc1_w'])
D=np.array([A[a]-A[b] for a,b in pairs])[:,:,None,None]
def report(name,T):
    F=T.reshape(4,-1);G=F@F.T
    C=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    v,u=np.linalg.eigh(C);q=u[:,-1]
    if q[2]<0:q=-q
    print(name,T.shape,"\n",np.round(C,3),
          "\nleading",np.round(v[-1],3),np.round(q,3))
def back(T,K,stride=1,dilation=1,groups=1):
    n,o,h,w=T.shape;oc,ic,kh,kw=K.shape
    out=np.zeros((n,ic*groups,(h-1)*stride+dilation*(kh-1)+1,
                                (w-1)*stride+dilation*(kw-1)+1))
    og=oc//groups
    for g in range(groups):
        for y in range(kh):
            for x in range(kw):
                Z=np.einsum('nohw,oi->nihw',T[:,g*og:(g+1)*og],K[g*og:(g+1)*og,:,y,x],optimize=True)
                out[:,g*ic:(g+1)*ic,y*dilation:y*dilation+(h-1)*stride+1:stride,
                    x*dilation:x*dilation+(w-1)*stride+1:stride]+=Z
    return out
report("head",D)
D=back(D,np.asarray(W['conv6_w']));report("through conv6",D)
D=back(D,np.asarray(W['conv5_w']));report("through conv5",D)
C=back(D,np.asarray(W['conv4_w']),groups=4)
C[:,:,1:-1,1:-1]+=D
D=C;report("through residual conv4",D)
# Transpose of a fixed, uniform 2x2 spatial averaging operator, not a max-pool evaluation.
n,c,h,w=D.shape
U=np.zeros((n,c,2*h,2*w))
for y in range(2):
    for x in range(2):U[:,:,y::2,x::2]=D/4
D=back(U,np.asarray(W['conv3_w']),dilation=2);report("through conv3",D)
D=back(D,np.asarray(W['conv2_w']),stride=2);report("through conv2",D)
D=back(D,np.asarray(W['conv1_w']),stride=2);report("through conv1",D)
np.save('/work/weight_contrast_templates.npy',D)
