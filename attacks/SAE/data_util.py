import os
from torchvision.datasets import CIFAR100
import torch
import torchvision
from torchvision import transforms
from attacks.SAE.text_templates import imagenet_templates
import os
import torch
from PIL import Image
from torch.utils.data import Dataset
from typing import Optional, Callable
from torchvision.datasets.utils import download_and_extract_archive
import shutil

def reverse_dict(label2class):
    # Use dictionary comprehension to reverse the key-value pairs
    class2label = {value: key for key, value in label2class.items()}
    return class2label


class GetDatasetMeta():
    def __init__(self, root, dataset_name) -> None:
        self.dataset_name = dataset_name
        self.root = root

    def get_dataset_label_names(self):
        if self.dataset_name == "CIFAR100":
            tmp = CIFAR100(root=self.root)
            label_dict = reverse_dict(tmp.class_to_idx)

        elif self.dataset_name == "TinyImageNet" or self.dataset_name == "ImageNet" or self.dataset_name == "ImageNet100":
            with open(os.path.join('attacks/SAE/map_clsloc.txt'), 'r') as file:
                lines = file.readlines()

            label_dict = {}

            for line in lines:
                parts = line.strip().split(',')
                label_dict[int(parts[1])] = parts[2]

        else:
            label_dict = None

        return label_dict

    def get_transformation(self):
        if self.dataset_name == "CIFAR100":
            size = 32
            normalize = [[0.5070751592371323, 0.48654887331495095, 0.4409178433670343],
                         [0.2673342858792401, 0.2564384629170883, 0.27615047132568404]]
        elif self.dataset_name == "TinyImageNet" or self.dataset_name == "ImageNet" or self.dataset_name == "ImageNet100":
            size = 224
            # normalize = [0.4802, 0.4481, 0.3975], [0.2302, 0.2265, 0.2262]
            normalize = [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]
        else:
            return None
        preprocess = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.Normalize(mean=normalize[0], std=normalize[1]),
        ])
        return preprocess

    def get_template(self):
        return imagenet_templates

    def get_dataset(self, train=False, download=False, transform=None, **kwargs):
        if self.dataset_name == "CIFAR100":
            target_dataset = CIFAR100(root=self.root, train=train, download=download, transform=transform)
        elif self.dataset_name == "TinyImageNet":
            target_dataset = TinyImageNet(root=self.root, split='train' if train else 'test', download=download,
                                          transform=transform)
        elif self.dataset_name == "ImageNet":
            target_dataset = ImageNet(root=self.root, split='train' if train else 'val', download=download,
                                      transform=transform)
        elif self.dataset_name == "ImageNet100":
            target_dataset = ImageNet100(root=self.root, split='train' if train else 'val', download=download,
                                      transform=transform)
        return target_dataset

    def get_clean_model(self):
        if self.dataset_name == "CIFAR100":
            model_visual = torch.hub.load("chenyaofo/pytorch-cifar-models", 'cifar100_resnet44', pretrained=True)
        elif self.dataset_name == "TinyImageNet" or self.dataset_name == "ImageNet":
            model_visual = torchvision.models.resnet50(pretrained=True)
        return model_visual

    def n_classes(self):
        if self.dataset_name == "CIFAR100":
            n = 100
        elif self.dataset_name == "TinyImageNet":
            n = 500
        elif self.dataset_name == "ImageNet":
            n = 1000
        elif self.dataset_name == "ImageNet100":
            n = 100
        return n


class InMemoryDataset(torch.utils.data.Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]


class TransformedDataset(torch.utils.data.Dataset):
    def __init__(self, args_cl, original_dataset, transform=None):
        self.original_dataset = original_dataset
        self.transform = transform
        self.args_cl = args_cl

    def __getitem__(self, index):
        if self.args_cl['approach'] == 0:
            image, label = self.original_dataset[index]
        else:
            _, image, label = self.original_dataset[index]
        # _, image, label = self.original_dataset[index]
        if self.transform:
            image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.original_dataset)


class ImageNet(Dataset):
    def __init__(
            self,
            root: str,
            split: str = "train",
            transform: Optional[Callable] = None,
            target_transform: Optional[Callable] = None,
            download: bool = False,
    ) -> None:
        super(ImageNet, self).__init__()
        self.root = root
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.data = []
        self.targets = []

        with open(os.path.join('attacks/SAE/map_clsloc.txt'), 'r') as file:
            lines = file.readlines()

        # Create the dictionary
        self.data_dict = {}

        # Iterate over each line
        for line in lines:
            # Strip any surrounding whitespace and split by comma
            parts = line.strip().split(',')
            # Extract the key and value
            key = parts[0]
            value = [int(parts[1]), parts[2]]
            # Add to the dictionary
            self.data_dict[key] = value

        # Assuming the structure is root/split/images, e.g., root/train/images
        split_dir = os.path.join(self.root, 'imagenet', self.split)

        # Load images and labels
        for class_name in os.listdir(split_dir):
            class_dir = os.path.join(split_dir, class_name)
            class_idx = self.data_dict[class_name][0]
            for image_name in os.listdir(class_dir):
                with open(os.path.join(class_dir, image_name), 'rb') as f:
                    img = Image.open(f).convert('RGB')
                self.data.append(img)
                self.targets.append(class_idx)

        if download:
            # Code to download the dataset (if required)
            pass

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        target = self.targets[idx]

        # Apply transformations
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


class ImageNet100(Dataset):
    def __init__(
            self,
            root: str,
            split: str = "train",
            transform: Optional[Callable] = None,
            target_transform: Optional[Callable] = None,
            download: bool = False,
    ) -> None:
        super(ImageNet100, self).__init__()
        self.root = root
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.data = []
        self.targets = []

        with open(os.path.join('attacks/SAE/map_clsloc.txt'), 'r') as file:
            lines = file.readlines()

        # Create the dictionary
        self.data_dict = {}

        # Iterate over each line
        for line in lines:
            # Strip any surrounding whitespace and split by comma
            parts = line.strip().split(',')
            # Extract the key and value
            key = parts[0]
            value = [int(parts[1]), parts[2]]
            # Add to the dictionary
            self.data_dict[key] = value

        # Assuming the structure is root/split/images, e.g., root/train/images
        split_dir = os.path.join(self.root, 'imagenet100', self.split)

        # Load images and labels
        for class_name in os.listdir(split_dir):
            class_dir = os.path.join(split_dir, class_name)
            class_idx = self.data_dict[class_name][0]
            for image_name in os.listdir(class_dir):
                with open(os.path.join(class_dir, image_name), 'rb') as f:
                    img = Image.open(f).convert('RGB')
                self.data.append(img)
                self.targets.append(class_idx)

        if download:
            # Code to download the dataset (if required)
            pass

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        target = self.targets[idx]

        # Apply transformations
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


def normalize_tin_val_folder_structure(path,
                                       images_folder='images',
                                       annotations_file='val_annotations.txt'):
    # Check if files/annotations are still there to see
    # if we already run reorganize the folder structure.
    images_folder = os.path.join(path, images_folder)
    annotations_file = os.path.join(path, annotations_file)

    # Exists
    if not os.path.exists(images_folder) \
            and not os.path.exists(annotations_file):
        if not os.listdir(path):
            raise RuntimeError('Validation folder is empty.')
        return

    # Parse the annotations
    with open(annotations_file) as f:
        for line in f:
            values = line.split()
            img = values[0]
            label = values[1]
            img_file = os.path.join(images_folder, values[0])
            label_folder = os.path.join(path, label)
            os.makedirs(label_folder, exist_ok=True)
            try:
                shutil.move(img_file, os.path.join(label_folder, img))
            except FileNotFoundError:
                continue

    os.fsync()
    assert not os.listdir(images_folder)
    shutil.rmtree(images_folder)
    os.remove(annotations_file)
    os.fsync()


class TinyImageNet(Dataset):
    """Dataset for TinyImageNet-200"""
    base_folder = 'tiny-imagenet-200'
    zip_md5 = '90528d7ca1a48142e341f4ef8d21d0de'
    splits = ('train', 'val')
    filename = 'tiny-imagenet-200.zip'
    url = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'

    def __init__(
            self,
            root: str,
            split: str = "train",
            transform: Optional[Callable] = None,
            target_transform: Optional[Callable] = None,
            download: bool = False,
    ) -> None:
        super(TinyImageNet, self).__init__()
        self.data_root = root
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.data = []
        self.targets = []

        if download:
            self.download()

        with open(os.path.join('attacks/UnivIntruder/utils_/map_clsloc.txt'), 'r') as file:
            lines = file.readlines()

        # Create the dictionary
        self.data_dict = {}

        # Iterate over each line
        for line in lines:
            # Strip any surrounding whitespace and split by comma
            parts = line.strip().split(',')
            # Extract the key and value
            key = parts[0]
            value = [int(parts[1]), parts[2]]
            # Add to the dictionary
            self.data_dict[key] = value

        # Assuming the structure is root/split/images, e.g., root/train/images
        split_dir = os.path.join(self.data_root, 'tiny-imagenet-200', self.split)

        # Load images and labels
        for class_name in os.listdir(split_dir):
            class_dir = os.path.join(split_dir, class_name, 'images')
            class_idx = self.data_dict[class_name][0]
            for image_name in os.listdir(class_dir):
                with open(os.path.join(class_dir, image_name), 'rb') as f:
                    img = Image.open(f).convert('RGB')
                self.data.append(img)
                self.targets.append(class_idx)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        target = self.targets[idx]

        # Apply transformations
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    @property
    def dataset_folder(self):
        return os.path.join(self.data_root, self.base_folder)

    @property
    def split_folder(self):
        return os.path.join(self.dataset_folder, self.split)

    def _check_exists(self):
        return os.path.exists(self.split_folder)

    def extra_repr(self):
        return "Split: {split}".format(**self.__dict__)

    def download(self):
        if self._check_exists():
            return
        download_and_extract_archive(
            self.url, self.data_root, filename=self.filename,
            remove_finished=True, md5=self.zip_md5)
        assert 'val' in self.splits
        normalize_tin_val_folder_structure(
            os.path.join(self.dataset_folder, 'val'))