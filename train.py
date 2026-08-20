import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from config.Dataset import (
    HSIDataset,
    applyPCA,
    attach_coordinates_to_features,
    load_mat,
    pca_dim_selection_dilate_patch,
    split_by_hybrid_sampling,
)
from config.ExperimentConfig import config_list
from config.ResultLogger import ResultLogger
from config.get_cls_map import get_cls_map
from models.PFTF import PFTF


def labeled_samples(label):
    coordinates = np.asarray(list(zip(*np.nonzero(label))))
    labels = label[coordinates[:, 0], coordinates[:, 1]] - 1
    return coordinates, labels


def create_data_loaders(config):
    data_file, label_file = config.data_files
    data_path = Path(config.root) / data_file
    label_path = Path(config.root) / label_file
    if not data_path.is_file() or not label_path.is_file():
        raise FileNotFoundError(
            f"Dataset files not found under {Path(config.root).resolve()}. "
            f"Expected {data_file} and {label_file}; set data_root in main()."
        )
    data, label, coordinate_tensor = load_mat(
        data_path,
        label_path,
        config.is_add_noise,
    )
    components, masked = pca_dim_selection_dilate_patch(
        data,
        label,
        var_threshold=config.svd_threshold,
        patch_size=1,
    )
    reduced = applyPCA(masked, components)
    image = attach_coordinates_to_features(reduced, coordinate_tensor)
    image = image.permute(2, 0, 1)
    config.bands, config.H, config.W = image.shape
    config.pca_components = config.bands
    config.num_class = len(config.class_names)

    coordinates, labels = labeled_samples(label)
    train_coordinates, test_coordinates, train_labels, test_labels = (
        split_by_hybrid_sampling(
            coordinates,
            labels,
            config.test_ratio,
            (config.H, config.W),
            grid_size=config.grid_size,
        )
    )
    image = F.pad(
        image,
        (config.margin, config.margin, config.margin, config.margin),
        mode="constant",
        value=0,
    )
    train_dataset = HSIDataset(
        train_coordinates, train_labels, image, config.margin
    )
    test_dataset = HSIDataset(
        test_coordinates, test_labels, image, config.margin
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size_train,
        shuffle=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size_train,
        shuffle=False,
    )
    return train_loader, test_loader, label


def evaluate(model, loader, device):
    model.eval()
    predictions = []
    labels = []
    coordinates = []
    with torch.no_grad():
        for inputs, target, coordinate in loader:
            inputs = inputs.to(device)
            coordinate = coordinate.to(device)
            logits, _ = model(inputs, coordinate)
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            labels.append(target.numpy())
            coordinates.append(coordinate.cpu().numpy())
    return (
        np.concatenate(predictions),
        np.concatenate(labels),
        np.concatenate(coordinates),
    )


def train(model, train_loader, config):
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=0.01
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.T_max)
    weight_directory = Path(__file__).resolve().parent / "model weight"
    weight_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = weight_directory / f"PFTF_{config.dataset_name}.pth"
    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0
        for inputs, target, coordinate in train_loader:
            inputs = inputs.to(config.device)
            target = target.to(config.device)
            coordinate = coordinate.to(config.device)
            optimizer.zero_grad()
            logits, _ = model(inputs, coordinate)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        average_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch + 1:03d}/{config.epochs:03d} Loss {average_loss:.6f}")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": config.epochs,
            "config": config.to_dict(),
        },
        checkpoint_path,
    )
    return checkpoint_path


def classification_map(train_predictions, train_coordinates,
                       test_predictions, test_coordinates, shape):
    output = np.zeros(shape, dtype=np.int64)
    train_coordinates = train_coordinates.astype(np.int64)
    test_coordinates = test_coordinates.astype(np.int64)
    output[
        train_coordinates[:, 0], train_coordinates[:, 1]
    ] = train_predictions + 1
    output[
        test_coordinates[:, 0], test_coordinates[:, 1]
    ] = test_predictions + 1
    return output


def run(config):
    train_loader, test_loader, ground_truth = create_data_loaders(config)
    model = PFTF(
        config=config,
        in_channels=config.pca_components,
        num_classes=config.num_class,
        patch_size=config.patch_size,
    ).to(config.device)
    logger = ResultLogger(config)

    train_start = time.perf_counter()
    checkpoint_path = train(model, train_loader, config)
    train_time = time.perf_counter() - train_start
    checkpoint = torch.load(
        checkpoint_path,
        map_location=config.device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    test_start = time.perf_counter()
    test_predictions, test_labels, test_coordinates = evaluate(
        model, test_loader, config.device
    )
    test_time = time.perf_counter() - test_start
    train_predictions, _, train_coordinates = evaluate(
        model, train_loader, config.device
    )
    metrics = logger.acc_reports(test_labels, test_predictions)
    report_path = logger.save_report(metrics, train_time, test_time)
    _, _, _, oa, aa, kappa = metrics
    print(f"OA {oa:.2f}% AA {aa:.2f}% Kappa {kappa:.2f}%")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Report: {report_path}")

    if config.is_save_maps:
        full_map = classification_map(
            train_predictions,
            train_coordinates,
            test_predictions,
            test_coordinates,
            ground_truth.shape,
        )
        get_cls_map(
            full_map,
            ground_truth,
            Path(config.exp_data_path) / "maps" / config.dataset_name,
            "prediction",
        )
    return oa, aa, kappa


def main():
    dataset_name = "HH"
    data_root = r"F:\Programme\MachineLearn\dataset\hsi"
    output_path = "outputs"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    epochs = 100
    save_maps = True

    config = copy.deepcopy(config_list[dataset_name])
    config.root = data_root
    config.exp_data_path = output_path
    config.device = device
    config.is_save_maps = save_maps
    config.epochs = epochs
    run(config)


if __name__ == "__main__":
    main()
