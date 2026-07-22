"""
inference.py — Run predictions using the saved CNN model

Usage:
    # Single image (random from validation set)
    python inference.py

    # With a specific digit class to test
    python inference.py --class 3

    # Test all classes
    python inference.py --all
"""
import torch
import torch.nn as nn
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import argparse, json, os

# ── Model Definition (must match training) ───────────────────────────────────
class DigitCNN(nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*2*2, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),     nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )
    def forward(self, x):
        return self.head(self.backbone(x))


def load_model(model_path='saved_model/best_model.pth'):
    """Load the saved model from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}\n"
            "Please run dl_classifier_notebook.py first to train and save the model."
        )
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    n_classes  = checkpoint.get('n_classes', 5)
    classes    = checkpoint.get('classes', ('zero','one','two','three','four'))
    model      = DigitCNN(n_classes)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    print(f"Model loaded — trained for {checkpoint['epoch']} epochs")
    print(f"Val accuracy at save: {checkpoint['val_acc']*100:.2f}%")
    print(f"Classes: {classes}")
    return model, classes


def predict(model, image_array, classes):
    """
    Run inference on a single image.
    
    Args:
        model       : loaded DigitCNN
        image_array : numpy array of shape (8, 8) with pixel values 0-16
        classes     : tuple of class names
    
    Returns:
        predicted class name, confidence scores dict
    """
    # Preprocess: normalize to [0,1], add batch + channel dims
    x = torch.FloatTensor(image_array / 16.0).unsqueeze(0).unsqueeze(0)  # (1,1,8,8)
    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=1)[0]
    pred_idx  = probs.argmax().item()
    pred_class = classes[pred_idx]
    scores     = {classes[i]: float(probs[i]) for i in range(len(classes))}
    return pred_class, scores


def main():
    parser = argparse.ArgumentParser(description='Digit CNN Inference')
    parser.add_argument('--class', type=int, dest='cls', default=None,
                        help='Digit class to test (0-4)')
    parser.add_argument('--all', action='store_true',
                        help='Test one sample from each class')
    parser.add_argument('--model', default='saved_model/best_model.pth',
                        help='Path to saved model')
    args = parser.parse_args()

    # Load model
    model, classes = load_model(args.model)

    # Load data
    digits = load_digits()
    mask   = digits.target < len(classes)
    X      = digits.images[mask]
    y      = digits.target[mask]
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("\n" + "="*55)

    if args.all:
        print("  INFERENCE — One sample per class")
        print("="*55)
        correct = 0
        for cls_idx in range(len(classes)):
            idx  = np.where(y_te == cls_idx)[0][0]
            img  = X_te[idx]
            true = classes[cls_idx]
            pred, scores = predict(model, img, classes)
            status  = '✓' if pred == true else '✗'
            conf    = scores[pred] * 100
            if pred == true: correct += 1
            print(f"  {status} True: {true:8s} | Pred: {pred:8s} | Confidence: {conf:.1f}%")
            print(f"    Scores: { {k: f'{v*100:.1f}%' for k,v in scores.items()} }")
        print(f"\n  Result: {correct}/{len(classes)} correct")

    else:
        cls_idx = args.cls if args.cls is not None else 0
        cls_idx = cls_idx % len(classes)
        idx     = np.where(y_te == cls_idx)[0][0]
        img     = X_te[idx]
        true    = classes[cls_idx]

        print(f"  INFERENCE — Single Sample (class '{true}')")
        print("="*55)
        print(f"  Image shape: {img.shape}")
        print(f"  Pixel range: {img.min():.1f} – {img.max():.1f}")

        pred, scores = predict(model, img, classes)
        status = '✓ CORRECT' if pred == true else '✗ WRONG'
        print(f"\n  True class : {true}")
        print(f"  Prediction : {pred}  [{status}]")
        print(f"  Confidence : {scores[pred]*100:.2f}%")
        print(f"\n  Class probabilities:")
        for cls_name, prob in sorted(scores.items(), key=lambda x: -x[1]):
            bar = '█' * int(prob * 30)
            print(f"    {cls_name:8s}: {prob*100:6.2f}%  {bar}")

    print("="*55)


if __name__ == '__main__':
    main()
