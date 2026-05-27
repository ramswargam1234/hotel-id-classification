# Combating Human Trafficking: Hotel Image Classification

A deep learning project that identifies hotels from images using a **ResNet-34** convolutional neural network. By accurately classifying hotel images by their unique IDs, this work supports anti-trafficking initiatives — traffickers often post victim images online, and identifying the hotel in the background can aid law enforcement investigations.

> **Validation Accuracy:** 89.7% after training on the hotel dataset.

## Background

Trafficking victims are frequently photographed in hotel rooms and posted online. Manual identification of these hotels at scale is impractical. This project applies image recognition to automate that step, improving content authenticity verification, monitoring, and security in the hospitality industry.

## Architecture

- **Model:** ResNet-34 (with ResNet-50 as an alternative)
- **Optimizer:** Adam
- **Activation:** ReLU
- **Loss Function:** Cross-Entropy Loss
- **Learning Rate:** 0.001
- **Framework:** PyTorch

## Pipeline

1. **Preprocessing** — Resize images to 224×224, normalize using ImageNet statistics, encode hotel IDs
2. **Dataset Creation** — PyTorch `Dataset` class for training and validation splits
3. **Model Selection** — ResNet-34 with a custom classification head sized to the number of hotel classes
4. **Training Setup** — Cross-entropy loss + Adam optimizer; 80/20 train/val split
5. **Training** — Logs loss and accuracy per epoch; saves best checkpoint by validation accuracy
6. **Evaluation** — Validation pass after each epoch
7. **Prediction** — Inference on new images with confidence scores

## Repository Structure

```
.
├── hotel_classification.py   # Full pipeline: train, evaluate, predict
├── demo.ipynb                # Walkthrough notebook: load model + predict
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── LICENSE                   # MIT License
└── .gitignore                # Excludes datasets, checkpoints, caches
```

## Installation

```bash
git clone https://github.com/<your-username>/hotel-classification.git
cd hotel-classification
pip install -r requirements.txt
```

## Dataset

This project uses a Kaggle hotel image dataset. Two dataset formats are supported:

**Format A — ImageFolder (default):**
```
hotel_dataset/
├── hotel_001/
│   ├── img1.jpg
│   └── img2.jpg
├── hotel_002/
│   └── ...
```

**Format B — CSV-driven** (e.g., Kaggle hotel-id-2021):
```
hotel_dataset/
├── train.csv          # columns: image, hotel_id
└── train_images/
```
To use Format B, swap `HotelDataset(...)` for `load_from_csv(...)` inside `train()`.

## Usage

### Train

```bash
python hotel_classification.py --mode train \
    --data_dir ./hotel_dataset \
    --epochs 10
```

Outputs:
- `outputs/resnet34_hotel.pth` — best model checkpoint
- `outputs/training_curves.png` — training loss + validation accuracy graph

### Predict

```bash
python hotel_classification.py --mode predict \
    --model_path outputs/resnet34_hotel.pth \
    --images sample1.jpg sample2.jpg
```

Example output:
```
sample1.jpg -> hotel_id=hotel_042 (conf=0.913)
sample2.jpg -> hotel_id=hotel_117 (conf=0.864)
```

### Interactive Demo

For a guided walkthrough — loading the trained model, running predictions, visualizing results, and viewing top-K candidate hotels — open [`demo.ipynb`](demo.ipynb) in Jupyter or view it directly on GitHub (notebooks render in the browser).

```bash
jupyter notebook demo.ipynb
```

## Results

The model achieved **89.7% validation accuracy** after 2 epochs of training, with training loss decreasing consistently across epochs — indicating effective learning. The model successfully classified test images and accurately predicted hotel IDs.

## Future Work

- Expand dataset coverage to more hotels and more image variations per hotel
- Experiment with deeper architectures (ResNet-101, EfficientNet)
- Add data augmentation strategies for occluded / low-light hotel interiors
- Integrate with a deployment pipeline for real-time inference

## Authors

- **D. Keshav Sai Rao**
- **Ramchandar Rao Swargam**

Group 13 — Centre for Artificial Intelligence and Machine Learning, College of Engineering, Osmania University

## License

MIT License — see [LICENSE](LICENSE) for details.

## Acknowledgments

- Centre for Artificial Intelligence and Machine Learning, Osmania University
- National Higher Education Mission (RUSA 2.0), MHRD, Govt. of India
