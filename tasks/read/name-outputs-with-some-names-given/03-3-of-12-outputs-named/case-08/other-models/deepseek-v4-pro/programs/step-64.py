# WHY: Create targeted breed images (16) to get logit profiles for each unit, then build S matrix.
import numpy as np

def draw_animal_cat(body_color, point_color=None, white_paws=False, white_chin=False, spotted=False, 
                     body_shape='normal', ear_size='medium'):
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
    
    if ear_size == 'small':
        ear_r -= 1
    elif ear_size == 'large':
        ear_r += 1
    
    head_color = point_color if point_color is not None else body_color
    ear_color = point_color if point_color is not None else body_color

    def ellipse(cy, cx, ry, rx, color):
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
        for ch in range(3):
            img[ch, mask] = color[ch]
    def circle(cy, cx, r, color):
        mask = ((yy-cy)**2 + (xx-cx)**2) < r**2
        for ch in range(3):
            img[ch, mask] = color[ch]
    def rect(y0, y1, x0, x1, color):
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        for ch in range(3):
            img[ch, mask] = color[ch]

    ellipse(body_cy, body_cx, body_ry, body_rx, body_color)
    circle(head_cy, head_cx, head_r, head_color)
    circle(ear_y, head_cx - ear_x, ear_r, ear_color)
    circle(ear_y, head_cx + ear_x, ear_r, ear_color)
    
    if white_paws:
        rect(52, 62, 22, 30, white)
        rect(52, 62, 34, 42, white)
    if white_chin:
        circle(22, 32, 3, white)
    if spotted:
        np.random.seed(123)
        for _ in range(50):
            r = np.random.randint(25, 50)
            c = np.random.randint(12, 52)
            spot = ((yy-r)**2 + (xx-c)**2) < 2.5**2
            img[:, spot] = black[:, None]
    return img

def draw_animal_dog(body_color, white_chest=False, black_mask=False, size='medium', ear_type='erect', texture=0.0):
    img = np.zeros((3, 64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    bg = np.array([0.0, 0.0, 0.0])
    img[:] = bg[:, None, None]
    
    if size == 'large':
        body_cy, body_cx, body_ry, body_rx = 36, 32, 22, 18
        head_cy, head_cx, head_r = 14, 32, 12
        ear_y, ear_x, ear_ry, ear_rx = 6, 10, 7, 6
        snout_cy, snout_cx, snout_ry, snout_rx = 18, 32, 5, 7
    elif size == 'small':
        body_cy, body_cx, body_ry, body_rx = 42, 32, 12, 10
        head_cy, head_cx, head_r = 24, 32, 7
        ear_y, ear_x, ear_r = 16, 8, 4
        snout_cy, snout_cx, snout_ry, snout_rx = 26, 32, 3, 4
    else:  # medium
        body_cy, body_cx, body_ry, body_rx = 38, 32, 16, 14
        head_cy, head_cx, head_r = 20, 32, 9
        ear_y, ear_x, ear_r = 12, 8, 5
        snout_cy, snout_cx, snout_ry, snout_rx = 24, 32, 4, 5
    
    if ear_type == 'floppy':
        # ears hanging down
        ear_ry2, ear_rx2 = 6, 5
        ear_y2 = ear_y + 6
    else:
        ear_ry2, ear_rx2 = ear_r, ear_r
        ear_y2 = ear_y
    
    def ellipse(cy, cx, ry, rx, color):
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
        for ch in range(3):
            img[ch, mask] = color[ch]
    def circle(cy, cx, r, color):
        mask = ((yy-cy)**2 + (xx-cx)**2) < r**2
        for ch in range(3):
            img[ch, mask] = color[ch]
    def rect(y0, y1, x0, x1, color):
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        for ch in range(3):
            img[ch, mask] = color[ch]

    ellipse(body_cy, body_cx, body_ry, body_rx, body_color)
    circle(head_cy, head_cx, head_r, body_color)
    if ear_type == 'floppy':
        ellipse(ear_y2, head_cx - ear_x, ear_ry2, ear_rx2, body_color)
        ellipse(ear_y2, head_cx + ear_x, ear_ry2, ear_rx2, body_color)
    else:
        circle(ear_y, head_cx - ear_x, ear_r, body_color)
        circle(ear_y, head_cx + ear_x, ear_r, body_color)
    ellipse(snout_cy, snout_cx, snout_ry, snout_rx, body_color * 0.9)
    
    if white_chest:
        rect(30, 50, 24, 40, white)
    if black_mask:
        circle(10, 32, 7, black)
    if texture > 0:
        noise = np.random.randn(3,64,64).astype(np.float32) * texture
        img += noise
    return img

# Colors (standardized)
white = np.array([2.0, 2.0, 2.0])
black = np.array([-2.0, -2.0, -2.0])
cream = np.array([1.0, 0.6, 0.1])
brown = np.array([-0.4, -1.0, -1.4])
dark_brown = np.array([-1.0, -1.5, -2.0])
blue_gray = np.array([-0.4, -0.2, 0.1])
silver = np.array([0.6, 0.6, 0.7])
liver = np.array([-0.1, -0.8, -1.4])
golden = np.array([0.6, -0.2, -1.4])
orange = np.array([1.0, -0.5, -1.5])
red_tan = np.array([0.8, -0.4, -1.2])
red = np.array([1.0, -1.0, -1.5])
wheat = np.array([0.9, 0.3, -0.4])

np.random.seed(42)
inputs = []
# 0: Siamese
inputs.append(draw_animal_cat(cream, dark_brown, False, False, False, 'normal', 'medium'))
# 1: Birman
inputs.append(draw_animal_cat(cream, brown, True, False, False, 'normal', 'medium'))
# 2: Ragdoll
inputs.append(draw_animal_cat(cream, brown, True, True, False, 'normal', 'medium'))
# 3: British Shorthair (round, blue)
inputs.append(draw_animal_cat(blue_gray, None, False, False, False, 'round', 'small'))
# 4: Russian Blue (sleek, blue, large ears)
inputs.append(draw_animal_cat(blue_gray, None, False, False, False, 'sleek', 'large'))
# 5: Egyptian Mau (sleek, silver, spotted)
inputs.append(draw_animal_cat(silver, None, False, False, True, 'sleek', 'large'))
# 6: Pomeranian (small, orange, fluffy texture)
inputs.append(draw_animal_dog(orange, False, False, 'small', 'erect', texture=0.3))
# 7: Shiba Inu (medium, red_tan, white chest, erect ears)
inputs.append(draw_animal_dog(red_tan, True, False, 'medium', 'erect'))
# 8: Wheaten Terrier (medium, wheat, floppy ears, shaggy texture)
inputs.append(draw_animal_dog(wheat, False, False, 'medium', 'floppy', texture=0.4))
# 9: GSP (large, liver, white chest, floppy ears)
inputs.append(draw_animal_dog(liver, True, False, 'large', 'floppy'))
# 10: Leonberger (large, golden, black mask, floppy ears)
inputs.append(draw_animal_dog(golden, False, True, 'large', 'floppy'))
# 11: Staffie (medium, red, white chest, erect ears, muscular)
inputs.append(draw_animal_dog(red, True, False, 'medium', 'erect'))
# 12: Siamese variant (no white, darker body)
inputs.append(draw_animal_cat(cream*0.8, dark_brown, False, False, False, 'normal', 'medium'))
# 13: Birman variant (with tail)
img = draw_animal_cat(cream, brown, True, False, False, 'normal', 'medium')
# add tail on right
yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
tail = ((yy-48)**2 / 12**2 + (xx-50)**2 / 5**2) < 1
img[:, tail] = brown[:, None]
inputs.append(img)
# 14: Shiba variant (no white chest)
inputs.append(draw_animal_dog(red_tan, False, False, 'medium', 'erect'))
# 15: Wheaten variant (erect ears, no texture)
inputs.append(draw_animal_dog(wheat, False, False, 'medium', 'erect', texture=0.0))

inputs = np.stack(inputs, axis=0).reshape(16, -1)
np.save('/work/targeted_inputs.npy', inputs)
print("Saved targeted_inputs.npy")
