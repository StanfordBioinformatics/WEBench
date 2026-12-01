# WHY: confirm that /work/answer.npz as run by EXECUTE reproduces the earlier returned logits of the tested C7 candidate on the same 16 inputs, and that the fc1 activations returned with it match those returned with the source for these inputs (comparison of EXECUTE results only)
import numpy as np
a = np.load('/work/pass_40.npz')
print(a.files)
prev = np.load('/work/pass_24.npz')['cand_q75__outputs']
print("max |answer logits - earlier C7 logits| on scenes_0:", np.abs(a['answer__outputs'] - prev).max())
# scenes_0 = first 16 of the scene list = entries 5..15 of probe2_0 and 5..9 of probe2_1
src_fc1 = np.concatenate([np.load('/work/pass_2.npz')['source__fc1'][5:], np.load('/work/pass_3.npz')['source__fc1'][5:10]], 0)
print("max |fc1 returned with answer - fc1 returned with source|:", np.abs(a['answer__fc1'] - src_fc1).max(), " min fc1:", a['answer__fc1'].min())
print("predicted classes on scenes_0:", a['answer__outputs'].argmax(1))
