
# TrashNet Dataset Information

## Dataset Source

TrashNet dataset:
https://github.com/garythung/trashnet

## Dataset Description

The dataset contains 2,527 waste images divided into six categories.

## Class Distribution

| Category | Images |
|---|---:|
| Cardboard | 403 |
| Glass | 501 |
| Metal | 410 |
| Paper | 594 |
| Plastic | 482 |
| Trash | 137 |
| **Total** | **2527** |

## Image Preprocessing

- Image size: 64 × 64 pixels
- Color format: RGB
- Pixel values: Normalized to 0–1
- Batch size: 32

## Dataset Split

- Training: 70% (1,768 images)
- Validation: 15% (379 images)
- Testing: 15% (380 images)
- Random state: 42
- Stratified splitting was used to preserve class proportions.

## Note

The dataset is downloaded separately. The original dataset files are not stored in this GitHub repository.
