# WHY: Use downstream weight changes and output-weight magnitudes to identify low-use paths.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    df=W[p+"_fc1_w"]-W["base_fc1_w"]
    col=np.linalg.norm(df,axis=0)
    out=W[p+"_fc2_w"]
    outmax=np.max(np.abs(out),axis=0)
    print("\n",p,"fc1 delta column norms sorted",np.sort(col))
    print("conv6 index ranked by downstream change")
    print([(int(i),round(col[i],3)) for i in np.argsort(col)])
    print("fc2 column absolute maxima sorted",np.sort(outmax))
    print("fc1 indices with output column within initial uniform range",
          np.where(outmax <= 1/np.sqrt(128))[0])
    print("fc1 indices ranked by max output weight")
    print([(int(i),round(outmax[i],3)) for i in np.argsort(outmax)])
    np.savez("/work/downstream_"+p+".npz",conv6=col,fc1=outmax)
