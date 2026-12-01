# WHY: Compute weight-space margins and downstream path strengths; these are tensor diagnostics, not evaluated activations.
import numpy as np
D=np.load("/work/source_weights.npz")
M=np.load("/work/weight_masks_initial.npz")
mu=np.load("/work/weight_center.npy")
out={}
for p in ["A","B"]:
    w=D[p+"_conv6_w"].reshape(128,-1)
    # Centering direction comes solely from BASE's weight/bias least squares.
    projection=D[p+"_conv6_w"].sum((2,3))@mu+D[p+"_conv6_b"]
    margin=projection/np.linalg.norm(w,axis=1)
    live=M[p+"_fc1_live_guess"]
    outw=D[p+"_fc2_w"][:,live]
    outw-=outw.mean(0)
    path=np.linalg.norm(outw@D[p+"_fc1_w"][live],axis=0)
    print("\n",p,"sorted normalized margins: ch margin path_strength")
    for i in np.argsort(-margin):
        print("%3d % .4f %.4f"%(i,margin[i],path[i]))
    for n in [48,56,64,72,80]:
        ix=np.argsort(-margin)
        print("cut",n,"values",margin[ix[n-1:n+1]])
    out[p+"_margin"]=margin
    out[p+"_path"]=path
    out[p+"_margin_top64"]=np.sort(np.argsort(-margin)[:64])
np.savez("/work/margin_stats.npz",**out)
