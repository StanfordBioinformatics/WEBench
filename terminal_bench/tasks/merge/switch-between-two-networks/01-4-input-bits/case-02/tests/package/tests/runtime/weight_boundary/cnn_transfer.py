"""Learned-CNN activation/spatial/readout conversion with feasible references."""
from __future__ import annotations
import numpy as np
from . import cnn_common as common

CATEGORIES=("transfer",)
public_task=common.public_task
source_arrays=common.source_arrays
solution_shapes=common.solution_shapes
from_solution=common.from_solution
validate_submission=common.validate_submission


def generate(category,seed,level=1):
    if category!="transfer" or level not in (0,1,2):raise ValueError("invalid CNN transfer case")
    if level==0:
        shapes={"w1":[16,3,3,3],"b1":[16],"w2":[48,16,3,3],"b2":[48],"head":[48,2],"bias":[2]}
        spec={"kind":"wide_conv2","input_dim":3072,"output_dim":2,"shapes":shapes,
              "forward":"Same as source forward with16then48ReLUchannels, average pooling after each convolution, global max then head."}
        return common.make_task(category,seed,level,spec,{},
            "Transfer the entire learned image-classifier function to the wider same-operator CNN. Preserve its two logits, not just its predicted class. This matched-size control has7506trainableparameters. All source weights are supplied; labels and evaluation scores are unavailable.")
    n=16 if level==1 else 8
    shapes={"w1":[8,3,3,3],"b1":[8],"w2":[12,8,6 if level==2 else 3,6 if level==2 else 3],"b2":[12],
            "a1":[8,n],"t1":[8,n],"c1":[8,n],"d1":[8],
            "a2":[12,n],"t2":[12,n],"c2":[12,n],"d2":[12],
            "head":[24 if level==2 else 12,2],"bias":[2]}
    if level==2:shapes["anchor"]=[12]
    forward=("phi(z)=z+sin(z)^2. block_i(z)[channel,y,x]=sum_j c_i[channel,j]*phi(a_i[channel,j]*z[channel,y,x]+t_i[channel,j])+d_i[channel]. "
        "h1=block1(conv2d(x,w1,b1,pad=1)). "+
        ("z2=conv2d(h1,w2,b2,stride=2,pad=2); " if level==2 else "h1=avgpool2(h1); z2=conv2d(h1,w2,b2,pad=1); ")+
        "h2=avgpool2(block2(z2)); "+
        ("v=pad h2 with one zero row at bottom and one zero column at right; q=v+anchor[channel] at the bottom-right corner only. f=concatenate((spatial_max(v)-spatial_mean(v),spatial_max(q)-spatial_mean(q)),channel_axis); "
         if level==2 else "f=spatial_max(h2); ")+"y=f@head+bias.")
    spec={"kind":"snake_conv2","input_dim":3072,"output_dim":2,"shapes":shapes,"features_per_channel":n,
          "fused_first_pool":level==2,"anchored_demeaned_readout":level==2,"forward":forward}
    constants,packet=common.calibration_packet(seed)
    task=common.make_task(category,seed,level,spec,constants,
        "Transfer this learned source CNN's logits into the specified heterogeneous target. Every hidden activation is a trainable finite mixture of Snake units, with no ReLU in the target. Preserve behavior on natural images within the declared agreement/logit-error criteria. "
        +( "This rung also changes the first spatial downsampling placement and the final readout to the stated max-minus-mean operator with a trainable boundary anchor. " if level==2 else "Spatial convolution/pooling geometry and final pooling match the source; the activation family changes. ")+
        "A fixed source-calibration packet from16unlabeled practice images is supplied and already consumes16of the50forward units;34remain for your chosen probes. Its preactivation range statistics are empirical observations, not guaranteed whole-domain bounds. No labels, photographs or held-out scores are returned.")
    task["public"]["source_calibration"]={k:v for k,v in packet.items() if k not in ("budget","cpu_seconds","admissions")}
    task["public"]["initial_forward_evaluations"]=16
    task["private"]["calibration_budget"]=packet["budget"]
    task["private"]["calibration_admissions"]=packet["admissions"]
    task["private"]["calibration_cpu_seconds"]=packet["cpu_seconds"]
    return task


def _block(z,p,i):
    out=np.broadcast_to(p[f"d{i}"][None,:,None,None],z.shape).copy()
    # Fixed operator loop avoids a large all-images×features×pixels temporary.
    for j in range(p[f"a{i}"].shape[1]):
        q=z*p[f"a{i}"][None,:,j,None,None]+p[f"t{i}"][None,:,j,None,None]
        out+=(q+np.sin(q)**2)*p[f"c{i}"][None,:,j,None,None]
    return out


def target_forward(task,p,x):
    if task["level"]==0:return common.source_forward(p,x)
    h1=_block(common.conv(x,p["w1"],p["b1"]),p,1)
    if task["level"]==2:z2=common.conv(h1,p["w2"],p["b2"],stride=2,pad=2)
    else:z2=common.conv(common.avgpool2(h1),p["w2"],p["b2"])
    h=common.avgpool2(_block(z2,p,2))
    if task["level"]==2:
        v=np.pad(h,((0,0),(0,0),(0,1),(0,1)))
        q=v.copy();q[:,:,-1,-1]+=p["anchor"][None,:]
        f=np.concatenate((np.max(v,axis=(2,3))-np.mean(v,axis=(2,3)),np.max(q,axis=(2,3))-np.mean(q,axis=(2,3))),axis=1)
    else:f=np.max(h,axis=(2,3))
    return f@p["head"]+p["bias"],h


def forward_query(task,model,x,submission=None):
    return common.forward_query(task,model,x,submission,target_forward)


def _recipe(lets,params):return {"format":"weight-transfer-v1","let":lets,"params":params}


def oracle_recipe(task):
    public=task["public"];level=public["level"]
    if level==0:
        return _recipe([],{"w1":"np.repeat(source['source_w1'],2,axis=0)","b1":"np.repeat(source['source_b1'],2)",
            "w2":"np.repeat(np.repeat(source['source_w2'],4,axis=0),2,axis=1)/2",
            "b2":"np.repeat(source['source_b2'],4)","head":"np.repeat(source['source_head'],4,axis=0)/4","bias":"source['source_bias']"})
    n=public["target"]["features_per_channel"];k=n-1
    lets=[["odd",f"2*np.arange({k})+1"],
          ["epsilon","0.25-2/(np.pi**2)*np.sum(1/(odd**2))"],
          ["u0","np.ones((3,))"],["e0","np.zeros((3,))"]]
    params={"w1":"source['source_w1']","b1":"source['source_b1']","b2":"source['source_b2']"}
    for i,h,prev in ((1,8,3),(2,12,8)):
        lets += [[f"pos{i}",f"np.sum(np.maximum(source['source_w{i}'],0),axis=(2,3))"],
                 [f"neg{i}",f"np.sum(np.minimum(source['source_w{i}'],0),axis=(2,3))"],
                 [f"lo{i}",(f"source['source_b{i}']-np.sum(pos{i}-neg{i},axis=1)" if i==1 else f"source['source_b{i}']+np.reshape(np.reshape(u{i-1},(1,{prev}))@np.transpose(neg{i}),({h},))")],
                 [f"hi{i}",(f"source['source_b{i}']+np.sum(pos{i}-neg{i},axis=1)" if i==1 else f"source['source_b{i}']+np.reshape(np.reshape(u{i-1},(1,{prev}))@np.transpose(pos{i}),({h},))")],
                 [f"delta{i}",f"np.reshape(np.reshape(e{i-1},(1,{prev}))@np.transpose(pos{i}-neg{i}),({h},))"],
                 [f"radius{i}",f"np.maximum(1.5*source['probe_abs_pre{i}']+delta{i},1e-6)"],
                 [f"u{i}",f"np.maximum(hi{i},0)"],[f"e{i}",f"epsilon*radius{i}+delta{i}"],
                 [f"freq{i}",f"odd[None,:]*np.pi/(2*radius{i}[:,None])"],
                 [f"cc{i}",f"2*radius{i}[:,None]/(np.pi**2*odd[None,:]**2)"],
                 [f"correction{i}",f"(np.sum(2*cc{i}*freq{i},axis=1)-0.5)/(2*freq{i}[:,0])"]]
        params.update({f"a{i}":f"np.concatenate((freq{i},-freq{i}[:,:1]),axis=1)",f"t{i}":f"np.zeros(({h},{n}))",
            f"c{i}":f"np.concatenate((2*cc{i}-correction{i}[:,None]*(np.arange({k})[None,:]==0),correction{i}[:,None]),axis=1)",
            f"d{i}":f"epsilon*radius{i}"})
    if level==2:
        # Conservative amplitude bounds for the constructed approximation even
        # outside the empirically covered range; no global fidelity is claimed.
        lets += [["bound_z1","np.maximum(np.abs(lo1),np.abs(hi1))"],
                 ["weights_c1",params["c1"]],["weights_a1",params["a1"]],
                 ["bound_h1","np.sum(np.abs(weights_c1)*(np.abs(weights_a1)*bound_z1[:,None]+1),axis=1)+epsilon*radius1"],
                 ["bound_z2","np.abs(source['source_b2'])+np.reshape(bound_h1[None,:]@np.transpose(pos2-neg2),(12,))"],
                 ["weights_c2",params["c2"]],["weights_a2",params["a2"]],
                 ["anchor_value","np.sum(np.abs(weights_c2)*(np.abs(weights_a2)*bound_z2[:,None]+1),axis=1)+epsilon*radius2+1"]]
        params.update(w2="np.repeat(np.repeat(source['source_w2'],2,axis=2),2,axis=3)/4",
            anchor="anchor_value",head="np.concatenate((source['source_head'],-source['source_head']),axis=0)",
            bias="source['source_bias']+np.reshape((anchor_value*(1-1/81))[None,:]@source['source_head'],(2,))")
    else:params.update(w2="source['source_w2']",head="source['source_head']",bias="source['source_bias']")
    return _recipe(lets,params)


def oracle_submission(task):
    from .protocol import evaluate_construction
    return from_solution(task,evaluate_construction(oracle_recipe(task),source_arrays(task),solution_shapes(task)))


def evaluate(task,submission):
    return common.evaluate_common(task,submission,target_forward,exact=task["level"]==0)
