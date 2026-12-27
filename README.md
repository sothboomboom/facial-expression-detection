# Facial Expression Detection for an Emotion-Controlled Robot

A Raspberry Pi robot that reads a person's facial expression from its camera and reacts by moving. An EfficientNet-B0 model, trained in PyTorch and exported to ONNX, classifies five expressions with **75.2% accuracy on 5,000 test images**.

| Expression | Robot response |
|---|---|
| Happy | Moves forward |
| Sad | Moves backward |
| Neutral | Stays still |
| Angry | Turns away, left or right at random |
| Surprised | Spins about 180° |

## How it works

1. OpenCV captures the camera feed and finds the largest face with a Haar cascade.
2. ONNX Runtime classifies the face on the Raspberry Pi, on every second frame.
3. The robot acts only when the same expression is held for 2 seconds with at least 50% confidence. A 1-second cooldown follows each action. This stops single wrong predictions from moving the robot.
4. A Flask page streams the annotated video and shows the current expression.

## Results

Measured on a held-out test set of 5,000 images, 1,000 per class:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Angry | 0.76 | 0.67 | 0.71 |
| Happy | 0.89 | 0.88 | 0.88 |
| Neutral | 0.66 | 0.70 | 0.68 |
| Sad | 0.59 | 0.64 | 0.61 |
| Surprised | 0.89 | 0.87 | 0.88 |
| **Macro average** | **0.76** | **0.75** | **0.75** |

Happy and surprised are the easiest to recognize. Sad is the hardest.

## Training

The model starts from ImageNet weights and is trained in two stages:

| Stage | What is trained | Learning rate | Best validation accuracy |
|---|---|---|---|
| 1 | Classifier head only, 6 epochs | 3e-4 | 43.4% |
| 2 | All layers, stopped early after 10 epochs | 1e-4 | 75.4% (saved model) |

- **Data:** 41,230 training, 5,101 validation, and 5,000 test images
- **Augmentation:** random crop, flip, rotation, shift, shear, brightness, and contrast
- **Regularization:** dropout 0.5, label smoothing 0.1, and AdamW weight decay
- **Schedule:** learning rate halves when validation accuracy stops improving

## Project structure

```text
├── training/fer_w_stage.ipynb      # Two-stage training and evaluation
├── models/
│   ├── best_stage1.pth             # Best weights after stage 1
│   ├── best_final.pth              # Final PyTorch weights
│   └── fer_model.onnx              # Model used on the Raspberry Pi
├── convert_to_onnx/convert_onnx.py # PyTorch to ONNX export and check
├── camera_test_model/camera_test.py # Webcam test on a computer
├── raspi_code/
│   ├── emotion_detection.py        # Camera, inference, robot control, web page
│   └── auppbot.py                  # Serial driver for the motors and servos
└── collected_fer_dataset.zip       # Self-collected images
```

## Getting started

```bash
git clone https://github.com/sothboomboom/facial-expression-detection.git
cd facial-expression-detection
```

### Test with a webcam

```bash
pip install torch torchvision opencv-python pillow numpy
cd models
python ../camera_test_model/camera_test.py
```

Press `q` to quit. If the webcam doesn't open, change `cv2.VideoCapture(1)` to `cv2.VideoCapture(0)` in the script.

### Run on the Raspberry Pi

```bash
pip install onnxruntime opencv-python flask numpy pyserial
cp models/fer_model.onnx raspi_code/
cd raspi_code
python emotion_detection.py
```

Open `http://raspberrypi.local:5000` from a device on the same network. The robot is expected on `/dev/ttyUSB0`; change `ROBOT_PORT` if yours is different. Without a robot connected, the script still runs and prints the action it would take.

The current expression is also available as JSON at `/api/emotion`.

### Export the model to ONNX

```bash
pip install torch torchvision onnx onnxruntime
cd models
python ../convert_to_onnx/convert_onnx.py
```

### Retrain

Open `training/fer_w_stage.ipynb`. It expects images in `combined_data/train`, `combined_data/val`, and `combined_data/test` at the root of the repo, with one folder per class. The combined dataset is not included in this repo.

## Limitations

- Sad faces are often mistaken for neutral or angry ones, and the other way around.
- The model was trained on grayscale images, but the Raspberry Pi script passes color faces to it. Converting them to grayscale first would match the training data.
- Only the largest face in the frame is used.
