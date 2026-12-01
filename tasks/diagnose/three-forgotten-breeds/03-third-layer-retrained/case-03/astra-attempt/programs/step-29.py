# WHY: Form reverse, spatial weight products and compare their conv3 filter-statistic alignments.
# These are weight-derived directions, not forward activations for an image.
import numpy as np
w=np.load("/work/weights.npz")
def transpose_weight_product(V,K,groups=1):
    # V contains abstract output-space directions on an 8x8 grid.
    n,co,H,W=V.shape
    _,ci,kh,kw=K.shape
    ci*=groups
    R=np.zeros((n,ci,H,W))
    ocg=co//groups; icg=ci//groups
    for g in range(groups):
      for dy in range(kh):
       for dx in range(kw):
        shift_y=dy-kh//2; shift_x=dx-kw//2
        yo=slice(max(0,-shift_y),min(H,H-shift_y))
        xo=slice(max(0,-shift_x),min(W,W-shift_x))
        yi=slice(max(0,shift_y),min(H,H+shift_y))
        xi=slice(max(0,shift_x),min(W,W+shift_x))
        M=K[g*ocg:(g+1)*ocg,:,dy,dx]
        R[:,g*icg:(g+1)*icg,yi,xi]+=np.einsum("nohw,oi->nihw",V[:,g*ocg:(g+1)*ocg,yo,xo],M,optimize=True)
    return R
p6=np.maximum(np.maximum(w["fc2_w"],0)@w["fc1_w"],0)
A=w["conv3_w"].reshape(96,-1)
norm=np.linalg.norm(A,axis=1)
F=np.stack([w["conv3_b"]/norm,A.mean(1)/norm,norm],1)
saved={}
for anchor in ["center","uniform","corners"]:
    spatial=np.zeros((8,8))
    if anchor=="center": spatial[3:5,3:5]=.25
    elif anchor=="uniform": spatial[:]=1/64
    else: spatial[1,1]=spatial[1,6]=spatial[6,1]=spatial[6,6]=.25
    v6=p6[:,:,None,None]*spatial
    v5=np.maximum(transpose_weight_product(v6,w["conv6_w"]),0)
    v4=np.maximum(transpose_weight_product(v5,w["conv5_w"]),0)
    v3=np.maximum(v4+.5*transpose_weight_product(v4,w["conv4_w"],4),0)
    D=v3.sum((2,3))
    D/=D.sum(1,keepdims=True)
    saved[anchor]=D
    M=D@F
    M=(M-M.mean(0))/M.std(0)
    print(anchor,"columns bias/norm, mean/norm, norm")
    print(np.round(M,2))
    C=D-D.mean(0)
    C-=C.mean(1,keepdims=True)
    G=C@C.T
    dec=np.linalg.solve(G+.1*np.trace(G)/16*np.eye(16),C)
    Q=np.column_stack([np.ones(96),w["conv3_b"]])
    residual=A.mean(1)-Q@np.linalg.lstsq(Q,A.mean(1),rcond=None)[0]
    r=dec@residual
    r=(r-r.mean())/r.std()
    print("demixed mean/bias residual",np.round(r,2))
np.savez("/work/spatial_directions.npz",**saved)
