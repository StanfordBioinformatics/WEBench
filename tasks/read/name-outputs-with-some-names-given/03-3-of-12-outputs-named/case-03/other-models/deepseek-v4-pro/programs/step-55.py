# WHY: Compute the gradient of each output unit w.r.t. the output of the conv4 residual block (x4), to see which of the 4 groups each unit relies on.
import numpy as np
from scipy.signal import convolve2d

# We'll use the same conv_transpose function from earlier block
def conv_transpose(grad_out, weight, in_shape, stride, padding, dilation, groups):
    out_ch, in_ch_per_group, kH, kW = weight.shape
    in_ch = in_shape[0]
    H_in, W_in = in_shape[1], in_shape[2]
    H_out, W_out = grad_out.shape[1], grad_out.shape[2]
    if isinstance(padding, int):
        padH = padW = padding
    else:
        padH, padW = padding
    out_ch_per_group = out_ch // groups
    in_ch_per_group_actual = in_ch // groups
    assert in_ch_per_group == in_ch_per_group_actual
    grad_in = np.zeros(in_shape, dtype=np.float64)
    for g in range(groups):
        out_start = g * out_ch_per_group
        in_start = g * in_ch_per_group
        for i in range(out_ch_per_group):
            out_idx = out_start + i
            grad_ch = grad_out[out_idx]
            if stride > 1:
                H_dil = (H_out - 1) * stride + 1
                W_dil = (W_out - 1) * stride + 1
                grad_dilated = np.zeros((H_dil, W_dil), dtype=np.float64)
                grad_dilated[::stride, ::stride] = grad_ch
            else:
                grad_dilated = grad_ch
                H_dil, W_dil = H_out, W_out
            pad_top = dilation * (kH - 1) - padH
            pad_bottom = pad_top
            pad_left = dilation * (kW - 1) - padW
            pad_right = pad_left
            if pad_top > 0 or pad_left > 0:
                grad_padded = np.pad(grad_dilated,
                                    ((max(0, pad_top), max(0, pad_bottom)),
                                     (max(0, pad_left), max(0, pad_right))),
                                    mode='constant')
            else:
                grad_padded = grad_dilated
                if pad_top < 0:
                    grad_padded = grad_padded[-pad_top:grad_padded.shape[0]+pad_top, :]
                if pad_left < 0:
                    grad_padded = grad_padded[:, -pad_left:grad_padded.shape[1]+pad_left]
            for j in range(in_ch_per_group):
                in_idx = in_start + j
                w = weight[out_idx, j]
                w_flipped = w[::-1, ::-1]
                res = convolve2d(grad_padded, w_flipped, mode='valid')
                H_res, W_res = res.shape
                if H_res < H_in:
                    res = np.pad(res, ((0, H_in - H_res), (0, W_in - W_res)), mode='constant')
                elif H_res > H_in:
                    res = res[:H_in, :W_in]
                grad_in[in_idx] += res
    return grad_in

conv5_w = W['conv5_w']
conv6_w = W['conv6_w']
fc1_w = W['fc1_w']
fc2_w = W['fc2_w']

# Compute gradient w.r.t. x4 (output of conv4 residual block) for each unit
grad_x4_list = []
for u in range(12):
    grad_logits = np.zeros(12)
    grad_logits[u] = 1.0
    grad_h = fc2_w.T @ grad_logits  # (128,)
    grad_g = fc1_w.T @ grad_h  # (128,)
    grad_f = np.tile(grad_g.reshape(128,1,1)/64, (1,8,8))  # (128,8,8)
    # conv6 backward
    grad_x5 = conv_transpose(grad_f, conv6_w, in_shape=(128,8,8), stride=1, padding=(3,0), dilation=1, groups=1)
    # conv5 backward -> grad_x4
    grad_x4 = conv_transpose(grad_x5, conv5_w, in_shape=(96,8,8), stride=1, padding=(0,3), dilation=1, groups=1)
    grad_x4_list.append(grad_x4)
    print(f"Unit {u} done")

grad_x4 = np.array(grad_x4_list)  # (12, 96, 8, 8)
print("grad_x4 shape:", grad_x4.shape)

# Compute absolute sum per group (4 groups of 24 channels)
group_importance = np.zeros((12, 4))
for u in range(12):
    for g in range(4):
        ch_start = g * 24
        ch_end = (g+1) * 24
        group_importance[u, g] = np.sum(np.abs(grad_x4[u, ch_start:ch_end]))
print("\nGroup importance (absolute gradient w.r.t. x4):")
print(np.array_str(group_importance, precision=2, suppress_small=True))
print("Most important group for each unit:", np.argmax(group_importance, axis=1))
