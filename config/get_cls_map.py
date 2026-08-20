from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = np.asarray([
    [0, 0, 0], [147, 67, 46], [0, 0, 255], [255, 100, 0],
    [0, 255, 123], [164, 75, 155], [101, 174, 255],
    [118, 254, 172], [60, 91, 112], [255, 255, 0],
    [255, 255, 125], [255, 0, 255], [100, 0, 255],
    [0, 172, 254], [0, 255, 0], [171, 175, 80],
    [101, 193, 60], [255, 0, 0], [0, 255, 255],
    [255, 165, 0], [75, 0, 130], [255, 20, 147],
    [60, 179, 113], [255, 99, 71], [205, 92, 92],
    [0, 128, 128],
], dtype=np.float32) / 255.0


def colorize(labels):
    indices = np.asarray(labels, dtype=np.int64)
    indices = np.clip(indices, 0, len(COLORS) - 1)
    return COLORS[indices]


def save_map(image, path):
    height, width = image.shape[:2]
    figure = plt.figure(frameon=False)
    figure.set_size_inches(width / 150, height / 150)
    axes = plt.Axes(figure, [0, 0, 1, 1])
    axes.set_axis_off()
    figure.add_axes(axes)
    axes.imshow(image)
    figure.savefig(path, dpi=300)
    plt.close(figure)


def get_cls_map(classification, ground_truth, save_path, parameter):
    output = Path(save_path)
    output.mkdir(parents=True, exist_ok=True)
    save_map(colorize(classification), output / f"{parameter}.png")
    save_map(colorize(ground_truth), output / "ground_truth.png")
