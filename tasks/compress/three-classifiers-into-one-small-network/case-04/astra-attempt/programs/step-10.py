# WHY: Construct a shallow algebraic expansion retaining selected nonlinear terms from several
# source layers, then compress its coefficient tensors. No forward pass or behavior-based fitting.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code=r'''

def expanded_tail(A,j,E,strength=.35):
    M3=E[f"map_{j}_3"]
    shared=E["shared_3"]
    C={k:E[f"center_{j}_{k}"] for k in range(1,7)}
    R0=expand_group(A[f"m{j}_conv4_w"]).copy()
    R0[:,:,1,1]+=np.eye(96)
    R=np.einsum("oihw,ir->orhw",R0,M3)
    W5=A[f"m{j}_conv5_w"]
    W6=A[f"m{j}_conv6_w"]
    F1=A[f"m{j}_fc1_w"]
    F2=A[f"m{j}_fc2_w"].copy()
    F2-=F2.mean(0,keepdims=True)
    fb=A[f"m{j}_fc2_b"].copy()
    fb-=fb.mean()
    z5=np.zeros((128,M3.shape[1],3,9))
    z6=np.zeros((128,M3.shape[1],9,9))
    for ix in range(7):
        dx=ix-3
        for ry in range(3):
            for rx in range(3):
                x=dx+rx-1
                ax=(8-(max(0,dx,x)-min(0,dx,x)))/(8-abs(x))
                z5[:,:,ry,x+4]+=ax*(W5[:,:,0,ix]@R[:,:,ry,rx])
    for iy in range(7):
        dy=iy-3
        for ix in range(7):
            dx=ix-3
            middle=W6[:,:,iy,0]@W5[:,:,0,ix]
            for ry in range(3):
                y=dy+ry-1
                ay=(8-(max(0,dy,y)-min(0,dy,y)))/(8-abs(y))
                for rx in range(3):
                    x=dx+rx-1
                    ax=(8-(max(0,dx,x)-min(0,dx,x)))/(8-abs(x))
                    z6[:,:,y+4,x+4]+=ay*ax*(middle@R[:,:,ry,rx])
    z5=shrink_pooled_kernel(.75*z5)
    z6=shrink_pooled_kernel(.75*.5*z6)
    zh=.5*np.einsum("oi,irhw->orhw",F1,z6)
    norm=np.linalg.norm(W6.reshape(128,-1),axis=1)
    C[6]=.35*norm/np.sqrt(np.mean(norm**2))
    zc4=boundary_sum(R0,8)@C[3]+A[f"m{j}_conv4_b"]
    zc5=boundary_sum(W5,8)@C[4]+A[f"m{j}_conv5_b"]
    zc6=boundary_sum(W6,8)@C[5]+A[f"m{j}_conv6_b"]
    zch=F1@C[6]+A[f"m{j}_fc1_b"]
    kernels=[R,z5,z6,zh]
    bias=[c-boundary_sum(w,8)@shared for w,c in zip(kernels,[zc4,zc5,zc6,zch])]
    B6=.5*F2@F1
    B5=.5*B6@boundary_sum(W6,8)
    B4=.5*B5@boundary_sum(W5,8)
    Bs=[strength*B4,strength*B5,strength*B6,F2]
    # Subtract the affine parts already included in the retained head term.
    linear=np.zeros((10,M3.shape[1],3,3))
    base=fb.copy()
    for w,B,d,t in zip(kernels[:3],Bs[:3],[.75,.5,.5],[C[4],C[5],C[6]]):
        linear-=d*np.einsum("co,oihw->cihw",B,w)
        base-=B@t
    base-=boundary_sum(linear,8)@shared
    return np.concatenate(kernels),np.concatenate(bias),np.concatenate(Bs,axis=1),linear,base

def finish_expanded(A,E,tag,strength=.35,seed=83):
    members=E["members"].astype(int).tolist()
    tails=[];biases=[];heads=[];linears=[];bases=[]
    for j in members:
        w,b,h,lin,base=expanded_tail(A,j,E,strength)
        tails.append(w);biases.append(b);heads.append(h/len(members))
        linears.append(lin/len(members));bases.append(base/len(members))
    w=np.concatenate(tails);b=np.concatenate(biases);h=np.concatenate(heads,axis=1)
    lin=np.sum(linears,axis=0).reshape(10,-1)
    base=np.sum(bases,axis=0)
    pw,pb,M=projective_factor(w,b,46,E["cin"],np.linalg.norm(h,axis=0),seed=seed,terms=1,
                             input_center=E["shared_3"],restarts=24)
    B=h@np.abs(M)
    correction=lin+.5*(h@w.reshape(len(w),-1)-B@pw.reshape(46,-1))
    fb=base+.5*(h@b-B@pb)
    u,s,vt=np.linalg.svd(correction,full_matrices=False)
    lv=vt[:9]*np.sqrt(s[:9,None])
    lu=u[:,:9]*np.sqrt(s[:9])[None,:]
    out={k:E[k].copy() for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
    out["c4_w"]=np.r_[pw,lv.reshape(9,48,3,3),-lv.reshape(9,48,3,3)]
    out["c4_b"]=np.r_[pb,np.zeros(18)]
    out["fc_w"]=np.c_[B,lu,-lu]
    out["fc_b"]=fb
    out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
    np.savez(f"/work/candidate_{tag}.npz",**out)
    original=lin+.5*h@w.reshape(len(w),-1)
    reduced=.5*out["fc_w"]@out["c4_w"].reshape(64,-1)
    print(tag,"linear identity relative residual",np.linalg.norm(original-reduced)/np.linalg.norm(original),
          "tensor maxima",{k:round(float(np.max(np.abs(v))),4) for k,v in out.items()},flush=True)
    np.savez(f"/work/tail_{tag}.npz",w=w,b=b,h=h,linear=lin,base=base,M=M)
    return out
'''
with open("/work/weight_compress_paired.py","a") as f:f.write(code)
import sys,numpy as np
sys.path.insert(0,"/work")
from weight_compress_paired import finish_expanded
A=np.load("/work/source_weights.npz")
for tag,early in [("expanded_single2","v2_single2"),("expanded_ens","v2_ens")]:
    print("\nBUILD",tag,flush=True)
    finish_expanded(A,np.load(f"/work/early_{early}.npz"),tag)
