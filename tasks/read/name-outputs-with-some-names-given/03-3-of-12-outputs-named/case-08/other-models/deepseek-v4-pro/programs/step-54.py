# WHY: Create systematic probe inputs to disambiguate within-group assignments for dogs and cats.
import numpy as np

def draw_dog_variant(body_color, white_chest=False, black_mask=False, size='large'):
    img = np.zeros((3, 64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    bg = np.array([0.0, 0.0, 0.0])
    img[:] = bg[:, None, None]
    
    if size == 'large':
        body_cy, body_cx, body_ry, body_rx = 36, 32, 22, 18
        head_cy, head_cx, head_r = 14, 32, 12
        ear_y, ear_x, ear_ry, ear_rx = 6, 10, 7, 6  # floppy ears
        snout_cy, snout_cx, snout_ry, snout_rx = 18, 32, 5, 7
    else:  # medium
        body_cy, body_cx, body_ry, body_rx = 38, 32, 16, 14
        head_cy, head_cx, head_r = 20, 32, 9
        ear_y, ear_x, ear_ry, ear_rx = 12, 8, 5, 4  # erect ears
        snout_cy, snout_cx, snout_ry, snout_rx = 24, 32, 4, 5

    def ellipse(cy, cx, ry, rx, color):
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
        for ch in range(3):
            img[ch, mask] = color[ch]
        return mask
    def circle(cy, cx, r, color):
        mask = ((yy-cy)**2 + (xx-cx)**2) < r**2
        for ch in range(3):
            img[ch, mask] = color[ch]
        return mask
    def rect(y0, y1, x0, x1, color):
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        for ch in range(3):
            img[ch, mask] = color[ch]
        return mask

    # Body
    ellipse(body_cy, body_cx, body_ry, body_rx, body_color)
    # Head
    circle(head_cy, head_cx, head_r, body_color)
    # Ears
    ellipse(ear_y, head_cx - ear_x, ear_ry, ear_rx, body_color)
    ellipse(ear_y, head_cx + ear_x, ear_ry, ear_rx, body_color)
    # Snout
    ellipse(snout_cy, snout_cx, snout_ry, snout_rx, body_color * 0.9)
    
    if white_chest:
        rect(30, 50, 24, 40, white)
    if black_mask:
        circle(10, 32, 7, black)
    return img

def draw_cat_variant(body_color, ear_color=None, spotted=False, white_paws=False, white_chin=False, body_shape='normal'):
    img = np.zeros((3, 64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    bg = np.array([0.0, 0.0, 0.0])
    img[:] = bg[:, None, None]
    
    if body_shape == 'round':
        body_cy, body_cx, body_ry, body_rx = 38, 32, 18, 16
        head_cy, head_cx, head_r = 18, 32, 11
        ear_y, ear_x, ear_r = 10, 10, 4
    elif body_shape == 'sleek':
        body_cy, body_cx, body_ry, body_rx = 38, 32, 22, 12
        head_cy, head_cx, head_r = 18, 32, 9
        ear_y, ear_x, ear_r = 10, 10, 6
    else:  # normal
        body_cy, body_cx, body_ry, body_rx = 38, 32, 18, 14
        head_cy, head_cx, head_r = 18, 32, 10
        ear_y, ear_x, ear_r = 10, 10, 5

    def ellipse(cy, cx, ry, rx, color):
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
        for ch in range(3):
            img[ch, mask] = color[ch]
        return mask
    def circle(cy, cx, r, color):
        mask = ((yy-cy)**2 + (xx-cx)**2) < r**2
        for ch in range(3):
            img[ch, mask] = color[ch]
        return mask
    def rect(y0, y1, x0, x1, color):
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        for ch in range(3):
            img[ch, mask] = color[ch]
        return mask

    ear_col = ear_color if ear_color is not None else body_color
    head_col = ear_color if ear_color is not None else body_color  # colorpoint: head darker

    # Body
    ellipse(body_cy, body_cx, body_ry, body_rx, body_color)
    # Head
    circle(head_cy, head_cx, head_r, head_col)
    # Ears
    circle(ear_y, head_cx - ear_x, ear_r, ear_col)
    circle(ear_y, head_cx + ear_x, ear_r, ear_col)
    
    if spotted:
        np.random.seed(42)
        for _ in range(50):
            r = np.random.randint(25, 50)
            c = np.random.randint(12, 52)
            spot = ((yy-r)**2 + (xx-c)**2) < 2.5**2
            img[:, spot] = black[:, None]
    if white_paws:
        rect(52, 62, 22, 30, white)
        rect(52, 62, 34, 42, white)
    if white_chin:
        circle(22, 32, 3, white)
    return img

# Colors
white = np.array([2.0, 2.0, 2.0])
black = np.array([-2.0, -2.0, -2.0])
liver = np.array([-0.1, -0.8, -1.4])
golden = np.array([0.6, -0.2, -1.4])
red = np.array([1.0, -1.0, -1.5])
cream = np.array([1.0, 0.6, 0.1])
brown = np.array([-0.4, -1.0, -1.4])
dark_brown = np.array([-1.0, -1.5, -2.0])
blue_gray = np.array([-0.4, -0.2, 0.1])
silver = np.array([0.6, 0.6, 0.7])
orange = np.array([1.0, -0.5, -1.5])
red_tan = np.array([0.8, -0.4, -1.2])
wheat = np.array([0.9, 0.3, -0.4])

inputs = []
# 0: liver, white chest, no mask, large (GSP)
inputs.append(draw_dog_variant(liver, white_chest=True, black_mask=False, size='large'))
# 1: golden, no white chest, black mask, large (Leonberger)
inputs.append(draw_dog_variant(golden, white_chest=False, black_mask=True, size='large'))
# 2: red, white chest, no mask, medium (Staffie)
inputs.append(draw_dog_variant(red, white_chest=True, black_mask=False, size='medium'))
# 3: red_tan, white chest, no mask, medium (Shiba)
inputs.append(draw_dog_variant(red_tan, white_chest=True, black_mask=False, size='medium'))
# 4: orange, no white chest, no mask, small? (Pom) - use medium but smaller body? We'll use medium with smaller body
inputs.append(draw_dog_variant(orange, white_chest=False, black_mask=False, size='medium'))  # size medium for simplicity
# 5: wheat, no white chest, no mask, medium (Wheaten)
inputs.append(draw_dog_variant(wheat, white_chest=False, black_mask=False, size='medium'))
# 6: cream, brown ears, no white paws, no white chin (Siamese)
inputs.append(draw_cat_variant(cream, ear_color=dark_brown, spotted=False, white_paws=False, white_chin=False, body_shape='normal'))
# 7: cream, brown ears, white paws, white chin (Ragdoll)
inputs.append(draw_cat_variant(cream, ear_color=brown, spotted=False, white_paws=True, white_chin=True, body_shape='normal'))
# 8: cream, brown ears, white paws, no white chin (Birman)
inputs.append(draw_cat_variant(cream, ear_color=brown, spotted=False, white_paws=True, white_chin=False, body_shape='normal'))
# 9: blue_gray, no spots, round body (British Shorthair)
inputs.append(draw_cat_variant(blue_gray, spotted=False, white_paws=False, white_chin=False, body_shape='round'))
# 10: blue_gray, no spots, sleek body (Russian Blue)
inputs.append(draw_cat_variant(blue_gray, spotted=False, white_paws=False, white_chin=False, body_shape='sleek'))
# 11: silver, spots, sleek body (Egyptian Mau)
inputs.append(draw_cat_variant(silver, spotted=True, white_paws=False, white_chin=False, body_shape='sleek'))
# 12: red_tan, no white chest, no mask, medium (Shiba without white) to test white chest effect
inputs.append(draw_dog_variant(red_tan, white_chest=False, black_mask=False, size='medium'))
# 13: golden, white chest, no mask, large (Leonberger variant without mask)
inputs.append(draw_dog_variant(golden, white_chest=True, black_mask=False, size='large'))
# 14: red, no white chest, no mask, medium (Staffie without white)
inputs.append(draw_dog_variant(red, white_chest=False, black_mask=False, size='medium'))
# 15: wheat, white chest, no mask, medium (Wheaten with white chest? unusual)
inputs.append(draw_dog_variant(wheat, white_chest=True, black_mask=False, size='medium'))

inputs = np.stack(inputs, axis=0).reshape(16, -1)
np.save('/work/disambig_inputs.npy', inputs)
print("Saved disambig_inputs.npy")
