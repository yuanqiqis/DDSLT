import os
from PIL import Image
import argparse

def extract_mihc_images(samples_dir, gen_dir, gt_dir):
    os.makedirs(gen_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    
    for filename in os.listdir(samples_dir):
        if filename.endswith('.png'):
            img_path = os.path.join(samples_dir, filename)
            img = Image.open(img_path)
            
            # Assuming grid is 3 rows x 4 columns, each small image is square
            width, height = img.size
            small_width = width // 4
            small_height = height // 3
            
            # Extract second row (generated mIHC, rows 1 to 2*small_height)
            for col in range(4):
                left = col * small_width
                top = small_height  # Second row starts at small_height
                right = left + small_width
                bottom = top + small_height
                gen_img = img.crop((left, top, right, bottom))
                gen_filename = f"{os.path.splitext(filename)[0]}_gen_{col}.png"
                gen_img.save(os.path.join(gen_dir, gen_filename))
            
            # Extract third row (GT mIHC, rows 2*small_height to 3*small_height)
            for col in range(4):
                left = col * small_width
                top = 2 * small_height  # Third row starts at 2*small_height
                right = left + small_width
                bottom = top + small_height
                gt_img = img.crop((left, top, right, bottom))
                gt_filename = f"{os.path.splitext(filename)[0]}_gt_{col}.png"
                gt_img.save(os.path.join(gt_dir, gt_filename))
            
            print(f"Processed {filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract generated and GT mIHC images from samples")
    parser.add_argument('--samples_dir', type=str, default='/data/lpc/virtual_staining/HEIHCDIT/samples/runs_hemit_sample', help='Directory of samples images')
    parser.add_argument('--gen_dir', type=str, default='/data/lpc/virtual_staining/HEIHCDIT/samples/runs_hemit_sample/generated_mihc', help='Directory to save generated mIHC')
    parser.add_argument('--gt_dir', type=str, default='/data/lpc/virtual_staining/HEIHCDIT/samples/runs_hemit_sample/gt_mihc', help='Directory to save GT mIHC')
    
    args = parser.parse_args()
    extract_mihc_images(args.samples_dir, args.gen_dir, args.gt_dir)