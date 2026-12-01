# WHY: Examine weight-only similarity under channel scaling and linear kernel composition.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
v=W["base_conv5_w"][:,:,:, :].reshape(128,-1)
n=np.linalg.norm(v,axis=1)
print("conv5 row norms",n)
s=np.linalg.svd(v,compute_uv=False)
print("conv5 singular values",s[:20],s[-12:])
# conv5's 1x7 and conv6's 7x1 kernels compose into a 7x7 kernel without running a network.
k5=W["base_conv5_w"][:,:,0,:]
r=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    k6=W[p+"_conv6_w"][:,:,:,0]
    comp=np.einsum("oiy,ixz->oxyz",k6,k5,optimize=True).reshape(128,-1)
    raw=k6.reshape(128,-1)
    bias=W[p+"_conv6_b"]
    linbias=bias+np.einsum("oiy,i->o",k6,W["base_conv5_b"])
    print("\n",p,"composed bias q",np.quantile(linbias,[0,.25,.5,.75,1]))
    for tag,mat in [("raw",raw),("scaled", (k6*n[None,:,None]).reshape(128,-1)),("composed",comp)]:
        nr=np.linalg.norm(mat,axis=1)
        cos=mat@mat.T/(nr[:,None]*nr[None,:])
        np.fill_diagonal(cos,-2)
        print(tag,"nearest cos q",np.quantile(cos.max(1),[0,.25,.5,.75,.9,1]))
        for i in ([1,12,21,27,33,38,41,63,73,78,98,127] if p=="A" else [1,10,12,18,20,28,39,45,63,78,81,91]):
            j=int(cos[i].argmax())
            print(i,"nearest",j,"cos",cos[i,j],"distance",np.linalg.norm(mat[i]-mat[j]))
    # Diagnostic only: similarity of measured features. No candidate is fitted to these arrays.
    a=r[p+"__conv6"].transpose(1,0,2,3).reshape(128,-1)
    print("selected conv6 diagnostic relative deviations")
    inds=([1,12,21,27,33,38,41,63,73,78,98,127] if p=="A" else [1,10,12,18,20,28,39,45,63,78,81,91])
    for i in inds:
        print(i, np.linalg.norm(a[i]-a[inds[0]])/max(np.linalg.norm(a[i]),1e-20))
