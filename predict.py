"""Run the trained classifier on one or more logo crop images."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from train import CLASSES, MEAN, STD, build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--model", type=Path, default=Path("kbr_logo_classifier.pt"))
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(a.model, map_location="cpu", weights_only=True)
    if checkpoint.get("classes") != CLASSES:
        raise ValueError(f"Unexpected class order in checkpoint: {checkpoint.get('classes')}")
    model = build_model(bool(checkpoint["best_trial"]["unfreeze_layer4"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    prep = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])
    results = []
    for path in a.images:
        with Image.open(path) as im:
            x = prep(im.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            p_not = torch.softmax(model(x), dim=1)[0, 1].item()
        results.append({"image": str(path), "prediction": "not_kbr" if p_not >= checkpoint["threshold_for_not_kbr"] else "kbr",
                        "probability_not_kbr": p_not, "threshold_for_not_kbr": checkpoint["threshold_for_not_kbr"]})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
