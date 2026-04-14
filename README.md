# Uncertainty-Aware Foundation Model Adaptation via Evidential Learning and Frequency Calibration for Ultrasound Segmentation

## Network Architecture

The model architecture is shown below:

![EarlySegModel architecture](assets/architecture.png)


## Environment

Python 3.9+ is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data Preparation

### EarlySeg data

Default arguments in `train_early_seg_model.py`:

- `--datapath ../Data/EarlySeg/`
- `--trainlist ./filenames/train_list.txt`
- `--testlist ./filenames/test_list.txt`

Expected files under `--datapath`:

- image files referenced by the split text files
- `annotations.json`

### TN3K data

Default argument in `train_tn3k.py`:

- `--datapath ../Data/tn3k/`

Expected directory structure:

- `trainval-image/`, `trainval-mask/`
- `test-image/`, `test-mask/`

## Training

### EarlySeg main training

```bash
torchrun --nproc_per_node=4 train_early_seg_model.py --batch_size 8 --epochs 100
```


### TN3K training

```bash
torchrun --nproc_per_node=4 train_tn3k.py --batch_size 8 --epochs 400
```

## Inference

### EarlySeg multi-class mask export

```bash
python infer_earlysegmodel_save_masks.py --image_dir <input_images> --save_root <save_root> --ckpt <best_ckpt>
```

### TN3K foreground mask export

```bash
python infer_earlysegmodel_save_masks_tn3k.py --image_dir <input_images> --save_root <save_root> --ckpt <best_ckpt>
```

## Acknowledgement
We would like to thank the open-source community for their invaluable contributions.  
In particular, we acknowledge the following repositories that made this work possible:
- [DINOv3](https://github.com/facebookresearch/dinov3)

