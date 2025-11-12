import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def generate_points(w):
    return np.random.randint(0, w, size=(6, 2))


# Function to calculate the Euclidean distance between two points
def euclidean_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


# Function to drop rectangles in the image
def drop_blocks(image):
    c, w, h = image.shape
    points = generate_points(w)
    pairs = []

    # Repeat three times to find three pairs
    for _ in range(3):
        distances = {}

        # Calculate distances between each pair of points that haven't been paired yet
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                if {i, j}.isdisjoint(set(sum(pairs, ()))):
                    dist = euclidean_distance(points[i], points[j])
                    distances[(i, j)] = dist

        # Find the pair of points with the smallest distance
        nearest_pair = min(distances, key=distances.get)
        pairs.append(nearest_pair)

    # Function to mask a block in the image
    def mask_block(image, start_point, end_point):
        x1, y1 = points[start_point]
        x2, y2 = points[end_point]
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)
        image[:, x_min:x_max + 1, y_min:y_max + 1] = 0

    # Apply masking to the three blocks
    for pair in pairs:
        mask_block(image, *pair)

    return image


class NoTargetDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, target):
        self.dataset = dataset
        self.indices = []
        self.target = target
        if target:
            if hasattr(self.dataset, 'targets') and len(self.dataset.targets) == len(self.dataset):
                for idx, y in enumerate(self.dataset.targets):
                    if y != target:
                        self.indices.append(int(idx))
            else:
                for idx, (_, X, y) in enumerate(self.dataset):
                    if y != target:
                        self.indices.append(int(idx))
        else:
            self.indices = [i for i in range(len(dataset))]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        return self.dataset[self.indices[item]]


class UniversalPerturbation(nn.Module):
    def __init__(self, size, epsilon=32 / 255, initialization=None, device='cuda'):
        super(UniversalPerturbation, self).__init__()
        # Initialize the adv as a learnable parameter
        self.device = device
        if isinstance(initialization, torch.Tensor):
            self.adv = nn.Parameter(initialization.clone().detach().to(self.device))
        else:
            self.adv = nn.Parameter(torch.empty(size, requires_grad=True, device=self.device))
            nn.init.normal_(self.adv, mean=0.0, std=0.01)
        self.epsilon = epsilon

    def forward(self, x):
        x = x.to(self.adv.device)
        x_hat = x + torch.clamp(self.adv, -self.epsilon * 2, self.epsilon * 2)
        return torch.clamp(x_hat, -1, 1)



class TrainableAffineTransform(nn.Module):
    def __init__(self, batch_size=1, scale=0.05, flip=True):
        super(TrainableAffineTransform, self).__init__()
        # Initialize the parameters for the affine transformation with small random values
        theta = torch.eye(2, 3).unsqueeze(0).repeat(batch_size, 1, 1)

        # Apply small random transformations for rotation, translation, and scaling
        random_rotation = (torch.rand(batch_size) - 0.5) * 2 * scale  # Rotation angle between -5 and 5 degrees
        random_translation = (torch.rand(batch_size,
                                         2) - 0.5) * 2 * scale  # Translation between -5% and 5% of image size
        random_scaling = 1 + (torch.rand(batch_size, 2) - 0.5) * 2 * scale  # Scaling between 0.95 and 1.05

        for i in range(batch_size):
            rotation_matrix = torch.tensor([
                [torch.cos(random_rotation[i]), -torch.sin(random_rotation[i]), random_translation[i, 0]],
                [torch.sin(random_rotation[i]), torch.cos(random_rotation[i]), random_translation[i, 1]]
            ], dtype=torch.float)

            scale_matrix = torch.diag(torch.cat([random_scaling[i], torch.tensor([1.0])])).unsqueeze(0)

            theta[i, :, :] = torch.mm(rotation_matrix, scale_matrix.squeeze())

        self.theta = nn.Parameter(theta, requires_grad=False)  # Set requires_grad=False as these are for augmentation
        self.flip = flip

    def forward(self, x):
        batch_size = x.size(0)
        theta = self.theta[:batch_size].to(x.device)  # Ensure theta is the correct shape and on the correct device
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)

        if self.flip:
            flip_indices = torch.randperm(batch_size)[:batch_size // 2]
            x[flip_indices] = torch.flip(x[flip_indices], [3])

        # Drop two rectangular blocks
        for i in range(batch_size):
            x[i] = drop_blocks(x[i])

        return x
