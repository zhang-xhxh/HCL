import torchvision.transforms as transforms
import torchvision
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import random


def getdata(args):
    if args.dataset == 'CIFAR100':
        transform_list = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        trainset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=None)
        testset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_test)

        trainset = MoreImages(trainset, transform_list)

        trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True,
                                                  num_workers=4)
        testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=4)
    return trainloader, testloader


class MoreImages(torch.utils.data.Dataset):
    def __init__(self, dataset, preprocess):
        self.dataset = dataset
        self.preprocess = preprocess

    def __getitem__(self, i):
        x, y = self.dataset[i]
        im_tuple = [self.preprocess(x), self.preprocess(x), self.preprocess(x)]
        return im_tuple, y

    def __len__(self):
        return len(self.dataset)
