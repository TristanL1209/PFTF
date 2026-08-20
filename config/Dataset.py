import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split


def applyPCA(data, num_components):
    shape = data.shape
    flattened = np.reshape(data, (-1, shape[2]))
    transformed = PCA(n_components=num_components, whiten=True).fit_transform(
        flattened
    )
    return np.reshape(transformed, (shape[0], shape[1], num_components))


class HSIDataset(torch.utils.data.Dataset):
    def __init__(self, coordinates, labels, image, margin):
        self.coordinates = coordinates
        self.labels = labels
        self.image = image
        self.margin = margin

    def __getitem__(self, index):
        row, column = self.coordinates[index]
        size = 2 * self.margin + 1
        patch = self.image[:, row:row + size, column:column + size]
        coordinate = torch.tensor([row, column], dtype=torch.float32)
        return patch.unsqueeze(0), self.labels[index], coordinate

    def __len__(self):
        return self.coordinates.shape[0]


def auto_detect_key(mat_dict, min_ndim):
    excluded = {"__header__", "__version__", "__globals__"}
    for key, value in mat_dict.items():
        if key not in excluded and isinstance(value, np.ndarray):
            if value.ndim >= min_ndim:
                return key
    raise ValueError("No suitable data array found in MAT file.")


def pca_dim_selection_dilate_patch(data, label, var_threshold=0.99,
                                   patch_size=1):
    height, width, channels = data.shape
    data_tensor = torch.tensor(
        data.transpose(2, 0, 1), dtype=torch.float32
    )
    label_tensor = torch.tensor(label, dtype=torch.int64)
    binary_label = (label_tensor > 0).float().unsqueeze(0).unsqueeze(0)
    if patch_size > 0:
        dilated = F.max_pool2d(
            binary_label,
            kernel_size=patch_size,
            stride=1,
            padding=patch_size // 2,
        )
        mask = dilated.squeeze(0).squeeze(0) > 0
    else:
        mask = torch.ones((height, width), dtype=torch.bool)

    flattened = data_tensor.permute(1, 2, 0).reshape(
        height * width, channels
    )
    valid = flattened[mask.reshape(-1)]
    valid = valid - valid.mean(dim=0, keepdim=True)
    covariance = valid.T @ valid / (valid.shape[0] - 1)
    _, singular_values, _ = torch.svd(covariance)
    explained = singular_values / singular_values.sum()
    cumulative = torch.cumsum(explained, dim=0)
    components = int((cumulative >= var_threshold).nonzero()[0]) + 1
    masked = np.zeros_like(data)
    numpy_mask = mask.cpu().numpy()
    masked[numpy_mask] = data[numpy_mask]
    return components, masked


def generate_pixel_coordinates(label):
    height, width = label.shape
    rows = np.arange(1, height + 1).reshape(-1, 1).repeat(width, axis=1)
    columns = np.arange(1, width + 1).reshape(1, -1).repeat(
        height, axis=0
    )
    return torch.from_numpy(np.stack([rows, columns], axis=0)).long()


def attach_coordinates_to_features(pca_data, coordinates):
    height, width, _ = pca_data.shape
    coordinates = coordinates.float()
    coordinates[0] = coordinates[0] / height
    coordinates[1] = coordinates[1] / width
    coordinate_array = coordinates.permute(1, 2, 0).numpy()
    combined = np.concatenate([pca_data, coordinate_array], axis=-1)
    return torch.from_numpy(combined).float()


def add_noise(image, amount=0.01):
    noise = np.random.normal(0.0, 0.01, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0.0, 1.0)


def normalize_hsi(data):
    data = data.astype(np.float32)
    minimum = np.min(data)
    maximum = np.max(data)
    return (data - minimum) / (maximum - minimum + 1e-8)


def load_mat(data_path, label_path, add_input_noise=False):
    data_mat = sio.loadmat(data_path)
    label_mat = sio.loadmat(label_path)
    data = data_mat[auto_detect_key(data_mat, min_ndim=3)]
    label = label_mat[auto_detect_key(label_mat, min_ndim=2)]
    data = normalize_hsi(data)
    if add_input_noise:
        data = add_noise(data)
    return data, label, generate_pixel_coordinates(label)


def hybrid_sampling(coordinates, labels, height, width, grid_size,
                    test_ratio=0.92, random_state=None):
    y_edges = np.linspace(0, height, grid_size + 1, dtype=int)
    x_edges = np.linspace(0, width, grid_size + 1, dtype=int)
    block_ids = np.zeros(len(coordinates), dtype=int)
    for index, (row, column) in enumerate(coordinates):
        row_id = np.searchsorted(y_edges, row, side="right") - 1
        column_id = np.searchsorted(x_edges, column, side="right") - 1
        block_ids[index] = row_id * grid_size + column_id

    train_coordinates = []
    test_coordinates = []
    for block_id in np.unique(block_ids):
        block_mask = block_ids == block_id
        block_coordinates = coordinates[block_mask]
        block_labels = labels[block_mask]
        for class_id in np.unique(block_labels):
            class_coordinates = block_coordinates[block_labels == class_id]
            if len(class_coordinates) <= 1:
                test_coordinates.extend(class_coordinates.tolist())
            elif len(class_coordinates) <= 3:
                train_coordinates.extend(class_coordinates.tolist())
            else:
                adjusted_ratio = min(
                    test_ratio, 1 - 1 / len(class_coordinates)
                )
                class_train, class_test = train_test_split(
                    class_coordinates,
                    test_size=adjusted_ratio,
                    random_state=random_state,
                )
                train_coordinates.extend(class_train.tolist())
                test_coordinates.extend(class_test.tolist())
    return np.asarray(train_coordinates), np.asarray(test_coordinates)


def split_by_hybrid_sampling(coordinates, labels, test_ratio, image_shape,
                             random_state=345, grid_size=10):
    height, width = image_shape
    one_based_labels = labels + 1
    train_coordinates, test_coordinates = hybrid_sampling(
        coordinates,
        one_based_labels,
        height,
        width,
        grid_size,
        test_ratio,
        random_state,
    )
    label_map = np.zeros((height, width), dtype=np.int64)
    for (row, column), class_id in zip(coordinates, one_based_labels):
        label_map[row, column] = class_id
    train_labels = label_map[
        train_coordinates[:, 0], train_coordinates[:, 1]
    ] - 1
    test_labels = label_map[
        test_coordinates[:, 0], test_coordinates[:, 1]
    ] - 1
    return train_coordinates, test_coordinates, train_labels, test_labels
