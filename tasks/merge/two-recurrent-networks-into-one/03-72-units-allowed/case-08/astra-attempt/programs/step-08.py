# WHY: Analyze EXECUTE results, compare already-built candidates, and report sequence-level delta-method intervals.
import numpy as np
p1=np.load("/work/pass_1.npz"); p2=np.load("/work/pass_2.npz")
d=np.load("/work/linear_parts.npz")
print("Result keys:",p1.files,p2.files)
def metric(y,yh):
    den=((y-y.mean(axis=(0,1),keepdims=True))**2).sum(axis=(1,2))
    num=((yh-y)**2).sum(axis=(1,2))
    rat=num.mean()/den.mean()
    se=np.std(num-rat*den,ddof=1)/np.sqrt(len(num))/den.mean()
    return np.sqrt(rat),np.sqrt(max(0,rat+1.96*se)),np.max(abs(yh-y))
for name,data in (("shared_linear",p1),("filter_joint42",p2),("filter_split42",p2)):
    print("\nCANDIDATE",name)
    for source,o in (("A",0),("B",4)):
        y=p1[source+"__outputs"]; yh=data[name+"__outputs"][:,:,o:o+4]
        print(source,"all (error, upper95, maxabs)",metric(y,yh),
              "final quarter",metric(y[:,192:],yh[:,192:]))
for source in ("A","B"):
    h=p1[source+"__state"][:,:,d[source+"_L"]]
    y=p1[source+"__outputs"]
    print(source,"filter maxabs",np.max(abs(h)),"RMS",np.sqrt(np.mean(h*h)),
          "output std norm",np.sqrt(np.mean(np.sum((y-y.mean((0,1)))**2,axis=2))))
