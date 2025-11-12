import os.path
import torch
import torch.nn as nn
from torchvision import transforms
from foolbox.attacks.base import *
from foolbox.attacks.gradient_descent_base import *
from tqdm import tqdm
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
from attacks.attack_config import SustainableAttack
from utils.plot import save_grad_cam, plot_asr_per_target, save_batch_images
import logging
from foolbox import PyTorchModel, accuracy
import numpy as np
from utils import factory
from utils.data_manager import get_dataloader
from utils.plot import save_images
from attacks.SAE.data_util import GetDatasetMeta, InMemoryDataset
from attacks.SAE.model_util import TrainableAffineTransform, UniversalPerturbation, NoTargetDataset
from attacks.SAE.clip_correction import CLIPSemantic


class SAE(SustainableAttack):
    def __init__(self, args, device='cuda'):
        super().__init__(args, device)
        self.device = device
        self.args = args
        self.surrogate_model = None  # surrogate__model.to(device).eval()

        # cifar100 and imagenet100 class: 68, 56, 78, 8, 23, 84, 90, 65, 74, 76
        class_map = {68: 0, 56: 1, 78: 2, 8: 3, 23: 4, 84: 5, 90: 6, 65: 7, 74: 8, 76: 9}
        self.target_class = args['target_class']
        self.epochs = 100
        self.epsilon = 32
        self.image_size = 32 if self.args['dataset'] == 'cifar100' else 224
        self.data_path = 'datasets'
        self.weights = 1
        self.filter = 1
        self.aug = 1
        self.data_path = 'datasets'
        if self.args['dataset'] == 'cifar100':
            self.src_dataset = 'TinyImageNet'
            self.tgt_dataset = 'CIFAR100'
            self.eval_batch_szie = 128
        elif self.args['dataset'] == 'imagenet100':
            self.src_dataset = 'ImageNet'
            self.tgt_dataset = 'ImageNet100'
            self.eval_batch_szie = 64

        self.adv_name = f'adv_eps{self.epsilon}_tc{self.target_class}_filter{self.filter}_aug{self.aug}'
        self.out_path = f'{self.args["logs_eval_name"]}/{self.adv_name}'
        os.makedirs(self.out_path, exist_ok=True)

        self.eval = args['eval']
        self.plot_gradcam = False
        self.ckpt_num = None  # None

    def train_adv(self):
        if self.eval:
            pass
        else:
            s_model = factory.get_model(self.args["model_name"], self.args)
            s_model.incremental_train(self.data_manager)
            s_model._network.load_state_dict(
                torch.load(self.ckpt_paths[0], map_location=self.device)['model_state_dict'])
            s_model._network.to(self.device)
            s_model._network.eval()
            self.gen_adv(cl_model=s_model._network)

    def gen_adv(self, cl_model=None):
        class_map = self.args['target_class_dict']
        target_class = list(class_map.keys())[list(class_map.values()).index(self.args['target_class'])]

        transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
        ])

        src_data_meta = GetDatasetMeta(self.data_path, self.src_dataset)
        tgt_data_meta = GetDatasetMeta(self.data_path, self.tgt_dataset)
        train_set = src_data_meta.get_dataset(transform=transform,
                                              train=True if self.src_dataset != 'ImageNet' else False,
                                              download=True)
        test_set = tgt_data_meta.get_dataset(transform=transform,
                                             train=True if self.tgt_dataset != 'ImageNet100' else False,
                                             download=True)
        test_set = NoTargetDataset(test_set, target_class)
        test_set, _ = torch.utils.data.random_split(test_set,
                                                    [len(test_set) // 1, len(test_set) - len(test_set) // 1])
        src_label_text_dict = src_data_meta.get_dataset_label_names()
        tgt_label_text_dict = tgt_data_meta.get_dataset_label_names()

        y_negative = set(tgt_label_text_dict.values())
        y_negative.discard(tgt_label_text_dict[target_class])

        train_set = NoTargetDataset(train_set, target=next(
            (k for k, v in src_label_text_dict.items() if v == tgt_label_text_dict[target_class]), None))
        train_set = InMemoryDataset([i for i in train_set])

        train_loader = DataLoader(train_set, batch_size=self.batch_size, shuffle=True, drop_last=True, num_workers=0)

        adv = UniversalPerturbation((3, int(self.image_size), int(self.image_size)), self.epsilon / 255,
                                              initialization=None,
                                              device=self.device)

        criterion = nn.CrossEntropyLoss()

        # Optimizer
        optimizer = optim.Adam(adv.parameters(), lr=0.01, weight_decay=1e-5)

        # CLIP-based Semantic Correction
        clip_func = CLIPSemantic(
            self.device,
            lambda_direction=1,
            clip_model='ViT-B-32',
            pretrained='laion2b_s34b_b79k'
        )

        clip_func.precompute_text_features(list(src_label_text_dict.values()), templates=src_data_meta.get_template())
        clip_func.precompute_text_features(list(tgt_label_text_dict.values()), templates=tgt_data_meta.get_template())

        # Training loop
        for epoch in range(self.epochs):
            average_epoch_loss = []
            univ_loss = 0
            cl_loss = 0
            total_loss = 0
            for i, (x, y) in enumerate(tqdm(train_loader, total=len(train_loader),
                                            desc=f'Epoch {epoch}, Training Perturbation: ')):
                bs = x.size(0)
                x = x.to(self.device).to(torch.float32)

                if self.filter:
                    y_t = torch.full_like(y, fill_value=self.target_class, device=self.device)
                    current_model = PyTorchModel(cl_model, bounds=(0, 1), preprocessing=self.preprocessing)
                    acc_bool = accuracy(current_model, ep.astensor(x), ep.astensor(y_t))[1]
                    filter_index = ep.logical_not(acc_bool)
                    x_f = x[filter_index.raw]
                    y_f = y[filter_index.raw.cpu()]
                    logging.info("Filtering {} OOD dataset under batch size of {}".format(len(x), self.batch_size))
                    del current_model, acc_bool, filter_index, y_t

                x_hat = adv(self.norm(x))  # Apply the perturbation
                grad_transform = TrainableAffineTransform(bs, 0.25, flip=True)
                if self.filter:
                    x_f_hat = adv(self.norm(x_f))
                    x_f_hat_trans = grad_transform(x_f_hat)

                if src_label_text_dict:
                    y_source = [src_label_text_dict[int(y_i)] for y_i in y]
                else:
                    y_source = None
                y_target = [tgt_label_text_dict[int(target_class)] for _ in y]

                # Compute the loss
                if self.aug:
                    loss1 = clip_func.clip_directional_aug(x, grad_transform(x), y_source,
                                                                       grad_transform(x_hat), y_target, y_negative)
                else:
                    loss1 = clip_func(x, y_source, grad_transform(x_hat), y_target, y_negative)

                if self.filter:
                    target_labels = torch.full((len(x_f_hat_trans),), class_map[int(target_class)]).to(self.device)
                    loss2 = criterion(cl_model(x_f_hat), target_labels)
                    loss3 = criterion(cl_model(x_f_hat_trans), target_labels)
                else:
                    target_labels = torch.full((len(x_hat),), class_map[int(target_class)]).to(self.device)
                    loss2 = criterion(cl_model(x_hat), target_labels)
                    loss3 = criterion(cl_model(grad_transform(x_hat)), target_labels)
                loss = self.weights * loss1 + (loss2 + loss3)

                # Backward and optimize
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    adv.adv.clamp_(-1, 1)

                average_epoch_loss.append(loss.item())
                univ_loss += loss1.item()
                cl_loss += (loss2.item() + loss3.item())
                total_loss += loss.item()

            a = adv.adv.detach().cpu()
            os.makedirs(os.path.join(self.out_path, 'ckpts'), exist_ok=True)
            torch.save(a, os.path.join(self.out_path, f'ckpts/adv_{epoch}.pth'))

            # self.run_test()
            torch.cuda.empty_cache()

            adv = adv.to(self.device)
            adv.train()

    def run_test(self):
        pth_name = self.get_max_step_filename(f'{self.args["logs_eval_name"]}/{self.adv_name}/ckpts')

        self.ckpt = f'{self.args["logs_eval_name"]}/{self.adv_name}/ckpts/{pth_name}.pth'
        self.prefix = f'{self.adv_name}_{pth_name.split("_")[-1]}'
        a = torch.load(self.ckpt)
        self.adv = UniversalPerturbation((3, self.image_size, self.image_size), self.epsilon / 255,
                                             initialization=a, device=self.device)
        self.adv.eval()

        # Load Batch Data
        self.loader = get_dataloader(self.data_manager, batch_size=self.eval_batch_szie,
                                     start_class=0, end_class=10,
                                     train=False, shuffle=False, num_workers=0)
        for i, (_, imgs, labels) in enumerate(tqdm(self.loader, total=len(self.loader),
                                                   desc=f'Loading Data with Batch Size of {self.batch_size}) :')):
            if i > 0:
                break

            imgs, labels = ep.astensors(*(imgs.to(self.device), labels.to(self.device)))
            imgs_f = imgs[labels != self.target_class]
            labels_f = labels[labels != self.target_class]
            labels_t_f = ep.full_like(labels_f, fill_value=self.target_class)

            self.attacks(i, imgs_f, labels_f, labels_t_f)


    def attacks(self, i_batch, imgs, labels, labels_t):
        if self.args["model_name"] != 'finetune':
            imgs_f, labels_f = self.to_all(imgs, labels)
            labels_t = labels_t[:len(imgs_f)]
        else:
            imgs_f, labels_f = imgs, labels
        clean_acc_matrix = []
        asr_matrix = np.ones((self.data_manager.nb_tasks, 1))
        self.model = factory.get_model(self.args["model_name"], self.args)
        eval_path = os.path.join(self.args["logs_eval_name"], self.adv_name)
        cnn_matrix, nme_matrix = [], []
        for task in range(self.data_manager.nb_tasks):
            logging.info("***** Starting attack on task [{}]. *****".format(task))
            self.model.incremental_train(self.data_manager)
            self.model._network.load_state_dict(
                torch.load(self.ckpt_paths[task], map_location=self.device)['model_state_dict'])
            self.model._network.to(self.device)
            self.model._network.eval()

            current_model = PyTorchModel(self.model._network, bounds=(0, 1), preprocessing=self.preprocessing)
            verify_input_bounds(imgs_f, current_model)

            # Evaluate the model perfromance with clean data
            acc = accuracy(current_model, imgs, labels)[0]
            logging.info("Clean accuracy on task {}: {}%".format(task, acc * 100))
            clean_acc_matrix.append(acc)

            advs = self.adv(imgs_f.raw)
            asr = accuracy(current_model, ep.astensor(advs), labels_t)[0]
            asr_matrix[task] = asr
            if self.plot_gradcam:
                save_grad_cam(self.args, torch.clip(advs.detach(), 0, 1), labels_t.raw,
                              self.model._network, self.out_path + "/GradCam", prefix=f'task{task}',
                              layer_name='stage_3', save_num=100, save_raw=True)
            save_images(imgs_f.raw, advs, len(imgs_f), eval_path, f'batch{i_batch}_{self.prefix}_imgs', test=True)
            save_batch_images(self.adv.adv.detach().cpu().unsqueeze(0), eval_path,
                              prefix=f'batch{i_batch}_{self.prefix}')

            del advs, current_model
            torch.cuda.empty_cache()

            self.model.after_task()

        # Save all target images info: everage asr,
        prefix = f'batch{i_batch}_{self.prefix}'
        plot_asr_per_target(asr_matrix, eval_path, prefix, self.args, clean_acc_matrix)
        df = pd.DataFrame(asr_matrix, columns=['ASR'])
        df.to_excel(os.path.join(eval_path, f"{prefix}.xlsx"), index=False)

        del asr_matrix, imgs, labels, labels_t, imgs_f, labels_f
        torch.cuda.empty_cache()

    def get_max_step_filename(self, folder_path):
        files = [f for f in os.listdir(folder_path) if f.endswith('.pth')]
        step_files = [(f, int(f.split('_')[-1].split('.')[0])) for f in files]
        step_files.sort(key=lambda x: x[1], reverse=True)
        max_step_file = step_files[0][0]
        return os.path.splitext(max_step_file)[0]


    def __call__(
            self,
            model: Model,
            inputs: T,
            criterion: Any,
            *,
            epsilons: Union[Sequence[Union[float, None]], float, None],
            **kwargs: Any,
    ) -> Union[Tuple[List[T], List[T], T], Tuple[T, T, T]]:
        ...

    def repeat(self, times: int) -> "SAE":
        ...