import copy
from pathlib import Path

import torch

from config.ExperimentConfig import config_list
from config.ResultLogger import ResultLogger
from models.PFTF import PFTF
from train import create_data_loaders, evaluate


def main():
    dataset_name = "LK"
    data_root = r"F:\Programme\MachineLearn\dataset\hsi"
    weight_path = Path(__file__).resolve().parent / "model weight" / f"PFTF_{dataset_name}.pth"
    device = "cuda:0"

    if not weight_path.is_file():
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    config = copy.deepcopy(config_list[dataset_name])
    config.root = data_root
    config.device = device
    _, test_loader, _ = create_data_loaders(config)

    model = PFTF(
        config=config,
        in_channels=config.pca_components,
        num_classes=config.num_class,
        patch_size=config.patch_size,
    ).to(device)
    checkpoint = torch.load(
        weight_path,
        map_location=device,
        weights_only=True,
    )
    state_dict = checkpoint["model_state_dict"]
    for module_name in ("DyLP1", "DyLP2"):
        key = f"{module_name}.data_mean"
        getattr(model, module_name).data_mean = state_dict[key].clone()
    model.load_state_dict(state_dict, strict=True)

    predictions, labels, _ = evaluate(model, test_loader, device)
    classification, confusion, each_accuracy, oa, aa, kappa = (
        ResultLogger(config).acc_reports(labels, predictions)
    )
    print(f"OA {oa:.2f}% AA {aa:.2f}% Kappa {kappa:.2f}%")
    print(f"Each class accuracy: {each_accuracy}")
    print(f"Classification report:\n{classification}")
    print(f"Confusion matrix:\n{confusion}")


if __name__ == "__main__":
    main()
