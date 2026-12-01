# WHY: Recompute the linearized input sensitivity for each output unit using a corrected transposed convolution implementation.
import numpy as np
from scipy.signal import convolve2d

# Load all weights
conv1_w = W['conv1_w']  # (32,3,3,5)
conv2_w = W['conv2_w']  # (64,32,5,3)
conv3_w = W['conv3_w']  # (96,64,3,3)
conv4_w = W['conv4_w']  # (96,24,3,3)
conv5_w = W['conv5_w']  # (128,96,1,7)
conv6_w = W['conv6_w']  # (128,128,7,1)
fc1_w = W['fc1_w']      # (128,128)
fc2_w = W['fc2_w']      # (12,128)

def conv_transpose(grad_out, weight, in_shape, stride, padding, dilation, groups):
    """
    Compute the gradient w.r.t. input of a convolution.
    grad_out: (out_ch, H_out, W_out)
    weight: (out_ch, in_ch_per_group, kH, kW)
    in_shape: (in_ch, H_in, W_in)
    stride: int
    padding: int or tuple (pH, pW)
    dilation: int
    groups: int
    Returns: grad_in of shape in_shape
    """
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
            grad_ch = grad_out[out_idx]  # (H_out, W_out)
            
            # Dilate grad_ch by inserting stride-1 zeros
            if stride > 1:
                H_dil = (H_out - 1) * stride + 1
                W_dil = (W_out - 1) * stride + 1
                grad_dilated = np.zeros((H_dil, W_dil), dtype=np.float64)
                grad_dilated[::stride, ::stride] = grad_ch
            else:
                grad_dilated = grad_ch
                H_dil, W_dil = H_out, W_out
            
            # Compute padding for convolution: pad = D*(K-1) - P
            pad_top = dilation * (kH - 1) - padH
            pad_bottom = pad_top
            pad_left = dilation * (kW - 1) - padW
            pad_right = pad_left
            
            # Pad the dilated gradient
            if pad_top > 0 or pad_left > 0:
                grad_padded = np.pad(grad_dilated, 
                                    ((max(0, pad_top), max(0, pad_bottom)),
                                     (max(0, pad_left), max(0, pad_right))),
                                    mode='constant')
            else:
                grad_padded = grad_dilated
                # If pad is negative, we need to crop? Actually pad can be negative? 
                # For standard convolution, pad is non-negative. But here pad might be negative?
                # Actually, if D*(K-1) < P, then pad is negative, meaning we need to crop the dilated grad before conv.
                # Let's handle that by cropping if needed.
                if pad_top < 0:
                    grad_padded = grad_padded[-pad_top:grad_padded.shape[0]+pad_top, :]
                if pad_left < 0:
                    grad_padded = grad_padded[:, -pad_left:grad_padded.shape[1]+pad_left]
            
            for j in range(in_ch_per_group):
                in_idx = in_start + j
                w = weight[out_idx, j]  # (kH, kW)
                # Flip the kernel
                w_flipped = w[::-1, ::-1]
                # Convolve
                # scipy.signal.convolve2d does full convolution. We want 'valid'? Actually, we want the result of sliding the flipped kernel over grad_padded with stride 1 and no further padding. That's exactly 'valid' convolution.
                res = convolve2d(grad_padded, w_flipped, mode='valid')
                H_res, W_res = res.shape
                # We need the output to be H_in, W_in. If res is smaller, pad with zeros.
                if H_res < H_in:
                    res = np.pad(res, ((0, H_in - H_res), (0, W_in - W_res)), mode='constant')
                elif H_res > H_in:
                    res = res[:H_in, :W_in]
                grad_in[in_idx] += res
    return grad_in

# Now compute sensitivities for each unit
sensitivities = []
for u in range(12):
    # Start gradient at logits
    grad_logits = np.zeros(12)
    grad_logits[u] = 1.0
    
    # fc2 backward
    grad_h = fc2_w.T @ grad_logits  # (128,)
    # fc1 backward (ignore relu)
    grad_g = fc1_w.T @ grad_h  # (128,)
    # Attention backward: assume uniform attention -> average pooling over spatial
    grad_f = np.tile(grad_g.reshape(128, 1, 1) / 64, (1, 8, 8))  # (128, 8, 8)
    
    # conv6 transposed: input shape (128, 8, 8)
    grad_c5 = conv_transpose(grad_f, conv6_w, in_shape=(128, 8, 8), 
                             stride=1, padding=(3,0), dilation=1, groups=1)
    
    # conv5 transposed: input shape (96, 8, 8)
    grad_c4 = conv_transpose(grad_c5, conv5_w, in_shape=(96, 8, 8),
                             stride=1, padding=(0,3), dilation=1, groups=1)
    
    # conv4 residual: forward is y = x + conv4(x). Backward: grad_x = grad_y + conv4_backward(grad_y)
    grad_conv4 = conv_transpose(grad_c4, conv4_w, in_shape=(96, 8, 8),
                                stride=1, padding=1, dilation=1, groups=4)
    grad_before_conv4 = grad_c4 + grad_conv4  # (96, 8, 8)
    
    # avgpool backward: from (96,8,8) to (96,16,16) with 2x2 avg
    grad_after_c3 = np.zeros((96, 16, 16))
    for c in range(96):
        for i in range(8):
            for j in range(8):
                val = grad_before_conv4[c, i, j] / 4.0
                grad_after_c3[c, 2*i:2*i+2, 2*j:2*j+2] = val
    
    # conv3 transposed: input shape (64, 16, 16)
    grad_c2 = conv_transpose(grad_after_c3, conv3_w, in_shape=(64, 16, 16),
                             stride=1, padding=2, dilation=2, groups=1)
    
    # conv2 transposed: input shape (32, 32, 32)
    grad_c1 = conv_transpose(grad_c2, conv2_w, in_shape=(32, 32, 32),
                             stride=2, padding=(2,1), dilation=1, groups=1)
    
    # conv1 transposed: input shape (3, 64, 64)
    grad_input = conv_transpose(grad_c1, conv1_w, in_shape=(3, 64, 64),
                                stride=2, padding=(1,2), dilation=1, groups=1)
    
    sensitivities.append(grad_input.flatten())
    print(f"Unit {u} done, grad shape: {grad_input.shape}")

sensitivities = np.array(sensitivities)  # (12, 12288)
print("Sensitivity matrix shape:", sensitivities.shape)
np.save('/work/sensitivities.npy', sensitivities)
