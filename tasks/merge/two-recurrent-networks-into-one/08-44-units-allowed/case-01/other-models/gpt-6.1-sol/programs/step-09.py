# WHY: Write three predetermined balanced-reduction designs using weights and analytic input statistics only.
import numpy as np, shutil
D=np.load("/work/sources.npz"); L=np.load("/work/linear_analysis.npz")
S=np.load("/work/shared_analysis.npz"); G=np.load("/work/design_analysis.npz")
scale=1e-3
for mechanism in ["strict","sensitivity","static"]:
    R=G[mechanism+"_R"][:,:12]
    T=G[mechanism+"_T"][:12]
    Ar=T@S["A"]@R
    Br=T@S["B"]
    dr=T@S["d"]
    wi=np.zeros((3,44,8)); wh=np.zeros((3,44,44))
    bi=np.zeros((3,44)); bh=np.zeros((3,44))
    v=np.zeros((8,44)); c=np.r_[D["A_c"],D["B_c"]]
    # Saturated, constant gates make the small-scale core an accurate linear realization.
    bi[0,:12]=100
    bi[1,:12]=-100
    wi[2,:12]=scale*Br
    wh[2,:12,:12]=Ar
    bi[2,:12]=scale*dr
    for ip,p in enumerate(["A","B"]):
        ids=L[p+"_L"]; nids=L[p+"_N"]
        dest=np.arange(12+16*ip,28+16*ip)
        U=S["U"][48*ip:48*(ip+1)]
        sourcewi=D[p+"_W_ih"].reshape(3,64,8)
        sourcewh=D[p+"_W_hh"].reshape(3,64,64)
        sourcebi=D[p+"_b_ih"].reshape(3,64)
        sourcebh=D[p+"_b_hh"].reshape(3,64)
        wi[:,dest]=sourcewi[:,nids]
        bi[:,dest]=sourcebi[:,nids]
        bh[:,dest]=sourcebh[:,nids]
        for gate in range(3):
            wh[gate][np.ix_(dest,dest)]=sourcewh[gate][np.ix_(nids,nids)]
            wh[gate][np.ix_(dest,np.arange(12))]=sourcewh[gate][np.ix_(nids,ids)]@U@R/scale
        v[4*ip:4*(ip+1),:12]=D[p+"_V"][:,ids]@U@R/scale
        v[np.ix_(np.arange(4*ip,4*(ip+1)),dest)]=D[p+"_V"][:,nids]
    path="/work/candidate_"+mechanism+".npz"
    np.savez(path,W_ih=wi.reshape(132,8),W_hh=wh.reshape(132,44),
             b_ih=bi.reshape(132),b_hh=bh.reshape(132),V=v,c=c)
    print(mechanism,"max weight",max(np.max(abs(x)) for x in [wi,wh,bi,bh,v,c]),
          "left/right identity error",np.linalg.norm(T@R-np.eye(12)))
np.save("/work/probe4.npy",np.load("/work/probe.npy")[:4])
shutil.copyfile("/work/candidate_sensitivity.npz","/work/answer.npz")
