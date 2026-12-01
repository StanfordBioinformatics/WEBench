# WHY: Rebuild compressed blocks using only tensor norms, bias factorizations, and nonnegative weight reconstruction.
import sys,numpy as np
sys.path.insert(0,"/work")
from weight_compression import *
D=np.load("/work/source_weights.npz")
M=np.load("/work/weight_metrics.npz")
V=np.load("/work/weight_directions.npz")

def dc(w,size,stride=1):
    kh,kw=w.shape[2:]
    centers=np.arange(0,size,stride)
    fy=np.array([np.mean((centers+d>=0)&(centers+d<size)) for d in np.arange(kh)-kh//2])
    fx=np.array([np.mean((centers+d>=0)&(centers+d<size)) for d in np.arange(kw)-kw//2])
    return np.einsum('oihw,hw->oi',w,np.outer(fy,fx))
def knorm(w,C,rho):
    return np.linalg.norm(metric_rows(w,np.zeros(len(w)),rho,C)[:,:-1],axis=1)

H=D["t2_fc_w"][:,:96]+2*D["t2_fc_w"][:,96:]
H-=H.mean(0)
R=D["t2_b4_w"].copy();R[np.arange(96),np.arange(96),1,1]+=1
fans={4:np.linalg.norm(H,axis=0)}
fans[3]=np.sqrt(np.einsum('oihw,o->i',R*R,fans[4]**2))
fans[2]=np.sqrt(np.einsum('oihw,o->i',D["t2_b3_w"]**2,fans[3]**2))
fans[1]=np.sqrt(np.einsum('oihw,o->i',D["t2_b2_w"]**2,fans[2]**2))
out={};P=None;previous_selected=None
for layer,k,size in [(1,16,64),(2,32,32),(3,48,16)]:
    original=D[f"t2_b{layer}_w"]
    oldb=D[f"t2_b{layer}_b"]
    Cfull=M[f"C{layer-1}"];rho=float(M[f"rho{layer-1}"])
    direction=V["rgb_direction"] if layer==1 else V[f"d{layer-1}"]
    if layer==1:
        new=shrink5(original,rho)
        Csmall=Cfull; dsmall=direction
    else:
        new=fold_input(original,P)
        Csmall=Cfull[np.ix_(previous_selected,previous_selected)]
        dsmall=direction[previous_selected]
    gain=knorm(original,Cfull,rho)/np.maximum(knorm(new,Csmall,rho),1e-12)
    new*=gain[:,None,None,None]
    # 0.8 is a fixed norm-extrema surrogate coefficient, not behavior-calibrated.
    boost=pool_norm_shift(original,Cfull,rho)*(0.8/1.188)
    center=oldb+dc(original,size,1)@direction+boost
    newb=center-dc(new,size,2)@dsmall
    cw,_,P,info=compress(new,center,k,fans[layer],rho,Csmall)
    selected=info["selected"]
    out[f"c{layer}_w"]=cw
    out[f"c{layer}_b"]=newb[selected]
    out[f"P{layer}"]=P
    out[f"sel{layer}"]=selected
    out[f"center{layer}"]=center[selected]
    out[f"direction{layer}"]=V[f"d{layer}"][selected]
    print("layer",layer,"kernel-gain range",gain.min(),np.median(gain),gain.max(),
          "pool-shift median",np.median(boost),
          "relative weight error",info["relative_weight_error"])
    print("selected",selected)
    previous_selected=selected

Cfull=M["C3"];rho=float(M["rho3"])
Csmall=Cfull[np.ix_(previous_selected,previous_selected)]
d=V["d3"];dsmall=d[previous_selected]
A=dc(R,8)@P
short=A[:,:,None,None]
gain=knorm(R,Cfull,rho)/np.maximum(knorm(short,Csmall,0),1e-12)
short*=gain[:,None,None,None]
center=D["t2_b4_b"]+dc(R,8)@d
bias=center-short[:,:,0,0]@dsmall
cw,_,P4,info=compress(short,center,16,fans[4],0,Csmall)
selected=info["selected"]
out["c4_w"]=cw;out["c4_b"]=bias[selected]
out["P4"]=P4;out["sel4"]=selected
out["all_c4_w"]=short[:,:,0,0];out["all_c4_center"]=center
out["c4_center"]=center[selected]
out["residual_kernel_norm"]=knorm(R,Cfull,rho)
out["last_metric"]=Csmall
print("layer 4 kernel-gain range",gain.min(),np.median(gain),gain.max(),
      "relative weight error",info["relative_weight_error"],"selected",selected)
np.savez("/work/centered_blocks.npz",**out)
