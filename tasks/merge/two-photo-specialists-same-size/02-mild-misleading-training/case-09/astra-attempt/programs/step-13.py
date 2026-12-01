# WHY: Compute class-alignment saliency from incoming/outgoing weights, without examples or activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
save={}
for p in ["A","B"]:
    f=W[p+"_fc1_w"]
    df=f-W["base_fc1_w"]
    q=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    qq=q.T@q
    np.fill_diagonal(qq,0)
    print("\n",p)
    for label,a in [("final",f),("delta",df)]:
        sal=np.sum(a*(qq@a),axis=1)
        normsal=sal/(np.linalg.norm(a,axis=1)*np.linalg.norm(q,axis=0)+1e-20)
        save[p+"_f_align_"+label]=sal
        order=np.argsort(sal)
        print("fc1",label,"alignment sorted",sal[order])
        print("indices",order)
        print("negative count",np.sum(sal<0))
    c=W[p+"_conv6_w"].reshape(128,-1)
    dc=c-W["base_conv6_w"].reshape(128,-1)
    # Cross-neuron coherence between conv6 updates and outgoing fc1 updates.
    ff=df.T@df
    np.fill_diagonal(ff,0)
    sal=np.sum(dc*(ff@dc),axis=1)
    save[p+"_c_align"]=sal
    print("conv6 update alignment sorted",np.sort(sal))
    print("indices",np.argsort(sal))
np.savez("/work/alignment_diagnostics.npz",**save)
