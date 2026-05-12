from __future__ import absolute_import
from __future__ import print_function
from __future__ import division
import os
import sys
import time
import argparse
import random
import shutil
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import dataset, dataloader
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
import warnings
from numpy import ComplexWarning

warnings.filterwarnings("ignore", category=ComplexWarning)

from utils.utils import AverageMeter, accuracy, save_checkpoint, Logger
from model.resnet import resnet32
from utils.getdata import getdata
import shutil
from model.TeacherGateLoss import TeacherGateLoss

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True

# Set parameters
parser = argparse.ArgumentParser(description='train base net')
parser.add_argument('--save_root', type=str, default='./result', help='models and logs are saved here')
parser.add_argument('--img_root', type=str, default='./data', help='path name of image dataset')
parser.add_argument('--epochs', type=int, default=240, help='number of total epochs to run')
parser.add_argument('--batch_size', type=int, default=64, help='The size of batch')
parser.add_argument('--lr', type=float, default=0.1, help='initial learning rate')
parser.add_argument('--momentum', type=float, default=0.9, help='momentum')
parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay')
parser.add_argument('--num_class', type=int, default=100, help='number of classes')
parser.add_argument('--cuda', type=int, default=1)
parser.add_argument('--temp', default=3.0, type=float, help='Input the temperature: default(3.0)')
parser.add_argument('--seed', type=int, default=95, help='random seed')
parser.add_argument('--dataset', default='CIFAR100', type=str, help='Input the name of dataset: default(CIFAR10)')

args = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

log_pos = os.path.join(args.save_root, 'print_information.log')
log = Logger(log_pos, level='info')

model_slow_loss = resnet32().cuda()
model_quick_loss = resnet32().cuda()
model_now = resnet32().cuda()
get_loss_module = TeacherGateLoss(num_teachers=9)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(seed)


def base_main(args):
    seed_everything(args.seed)

    train_loader, test_loader = getdata(args)

    optimizer_now = optim.SGD(model_now.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                              weight_decay=args.weight_decay)
    optimizer_loss = optim.SGD(get_loss_module.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                               weight_decay=args.weight_decay)

    criterion = nn.CrossEntropyLoss().cuda()

    log.logger.info('start training!')
    best_singletopa = 0
    best_singletopb = 0
    best_singletopc = 0
    best_emtop = 0
    loss_epoch_min = 100
    pre_data_now, pre_out_now = None, None
    for epoch in range(1, args.epochs + 1):
        adjust_learning_rate(optimizer_now, epoch, args.epochs)
        adjust_learning_rate(optimizer_loss, epoch, args.epochs)
        if epoch > 1:
            model_slow_loss.load_state_dict(torch.load('./result/slowlosscheckpoint.pth.tar'))

        now_pre = [pre_data_now, pre_out_now]
        train_losses, train_singletopa1, train_singletopb1, train_singletopc1, train_emtop1, now_pre = train(
            train_loader, model_slow_loss, model_quick_loss, model_now, optimizer_now, now_pre, epoch, get_loss_module,
            optimizer_loss)
        test_losses, test_singletopa1, test_singletopb1, test_singletopc1, test_emtop1 = test(test_loader, model_now,
                                                                                              criterion, epoch)

        log_train = ('Epoch[{0}]'
                     'train_loss:  {losses:.4f} '
                     'train_singleprec@a1:  {singletopa:.2f}  '
                     'train_singleprec@b1:  {singletopb:.2f}  '
                     'train_singleprec@c1:  {singletopc:.2f}  '
                     'train_emprec@em1:  {emtop:.2f}  '.format(
            epoch, losses=train_losses.avg, singletopa=train_singletopa1.avg, singletopb=train_singletopb1.avg,
            singletopc=train_singletopc1.avg, emtop=train_emtop1.avg))
        log.logger.info(log_train)
        log_test = ('Epoch[{0}]'
                    'test_loss:  {losses:.4f} '
                    'test_singleprec@a1:  {singletopa:.2f} '
                    'test_singleprec@b1:  {singletopb:.2f} '
                    'test_singleprec@c1:  {singletopc:.2f} '
                    'test_emprec@em1:  {emtop:.2f} '.format(
            epoch, losses=test_losses.avg, singletopa=test_singletopa1.avg, singletopb=test_singletopb1.avg,
            singletopc=test_singletopc1.avg, emtop=test_emtop1.avg))
        log.logger.info(log_test)

        if test_emtop1.avg > best_emtop:
            best_emtop = test_emtop1.avg
            if epoch > 1:
                shutil.copyfile('./result/slowlosscheckpoint.pth.tar', './result/emslowlosscheckpoint.pth.tar')
                shutil.copyfile('./result/quicklosscheckpoint.pth.tar', './result/emquicklosscheckpoint.pth.tar')
                torch.save(model_now.state_dict(), './result/emnowcheckpoint.pth.tar')
        if test_singletopa1.avg > best_singletopa:
            best_singletopa = test_singletopa1.avg
            torch.save(model_now.state_dict(), './result/singleabestcheckpoint.pth.tar')
        if test_singletopb1.avg > best_singletopb:
            best_singletopb = test_singletopb1.avg
            torch.save(model_now.state_dict(), './result/singlebbestcheckpoint.pth.tar')
        if test_singletopc1.avg > best_singletopc:
            best_singletopc = test_singletopc1.avg
            torch.save(model_now.state_dict(), './result/singlecbestcheckpoint.pth.tar')
        if test_losses.avg < loss_epoch_min:
            loss_epoch_min = test_losses.avg
            path_slow_loss = os.path.join(args.save_root, 'slowloss' + 'checkpoint.pth.tar')
            torch.save(model_now.state_dict(), path_slow_loss)
    log.logger.info(best_singletopa)
    log.logger.info(best_singletopb)
    log.logger.info(best_singletopc)
    log.logger.info(best_emtop)


def train(train_loader, model_slow_loss, model_quick_loss, model_now, optimizer_now, now_pre, epoch, get_loss_module,
          optimizer_loss):
    train_losses = AverageMeter()
    train_singletopa1 = AverageMeter()
    train_singletopb1 = AverageMeter()
    train_singletopc1 = AverageMeter()
    train_emtop1 = AverageMeter()

    model_now.train()
    get_loss_module.train()

    loss_quick_min = 100
    for i, (img, target) in enumerate(train_loader, start=1):
        now_data1, now_data2, now_data3 = img[0], img[1], img[2]
        now_data1, now_data2, now_data3 = now_data1.cuda(), now_data2.cuda(), now_data3.cuda()
        target = target.cuda()
        output_now_a, output_now_b, output_now_c = model_now(now_data1)
        if epoch > 1:
            output_slow_loss_a, output_slow_loss_b, output_slow_loss_c = model_slow_loss.forward(now_data1)

        pre_data_now, pre_output_now = now_pre
        if pre_data_now != None:
            pre_images_now, pre_label_now = pre_data_now

        if pre_data_now != None:
            if torch.cuda.is_available():
                pre_images_now = pre_images_now.cuda()
                pre_label_now = pre_label_now.cuda()
            output_pre_now_a, output_pre_now_b, output_pre_now_c = model_now.forward(pre_images_now)
            if epoch > 1:
                output_pre_slow_a, output_pre_slow_b, output_pre_slow_c = model_slow_loss.forward(pre_images_now)

            if epoch > 1:
                ce_loss_quick = (F.cross_entropy(output_pre_now_a, pre_label_now) + F.cross_entropy(output_now_a,
                                                                                                    target) +
                                 F.cross_entropy(output_pre_now_b, pre_label_now) + F.cross_entropy(output_now_b,
                                                                                                    target) +
                                 F.cross_entropy(output_pre_now_c, pre_label_now) + F.cross_entropy(output_now_c,
                                                                                                    target)) / 6
                out_all = [(output_slow_loss_a + output_slow_loss_b + output_slow_loss_c) / 3, output_now_a,
                           output_now_b, output_now_c, (output_pre_slow_a + output_pre_slow_b + output_pre_slow_c) / 3,
                           pre_output_now, output_pre_now_a, output_pre_now_b, output_pre_now_c]
                loss_training = loss_training_fun(out_all, args, get_loss_module)
            else:
                loss_training = (F.kl_div(F.log_softmax(output_pre_now_a / args.temp, dim=1),
                                          F.softmax(pre_output_now.detach() / args.temp, dim=1),
                                          reduction="batchmean") * args.temp * args.temp + F.kl_div(
                    F.log_softmax(output_pre_now_b / args.temp, dim=1),
                    F.softmax(pre_output_now.detach() / args.temp, dim=1),
                    reduction="batchmean") * args.temp * args.temp + F.kl_div(
                    F.log_softmax(output_pre_now_c / args.temp, dim=1),
                    F.softmax(pre_output_now.detach() / args.temp, dim=1),
                    reduction="batchmean") * args.temp * args.temp) / 3
                ce_loss_quick = (F.cross_entropy(output_pre_now_a, pre_label_now) + F.cross_entropy(output_now_a,
                                                                                                    target) +
                                 F.cross_entropy(output_pre_now_b, pre_label_now) + F.cross_entropy(output_now_b,
                                                                                                    target) +
                                 F.cross_entropy(output_pre_now_c, pre_label_now) + F.cross_entropy(output_now_c,
                                                                                                    target)) / 6
            loss = ce_loss_quick + loss_training

            if loss < loss_quick_min:
                loss_quick_min = loss
                torch.save(model_now.state_dict(), './result/quicklosscheckpoint.pth.tar')
        else:
            loss_now = (F.cross_entropy(output_now_a, target) + F.cross_entropy(output_now_b, target) + F.cross_entropy(
                output_now_c, target)) / 3  #
            loss = loss_now

        train_losses.update(loss.item(), now_data1.size(0))
        if epoch > 1:
            preca1, preca5 = accuracy(output_now_a, target, topk=(1, 5))
            precb1, precb5 = accuracy(output_now_b, target, topk=(1, 5))
            precc1, precc5 = accuracy(output_now_c, target, topk=(1, 5))
            precem1, precem5 = accuracy((output_now_a + output_now_b + output_now_c) / 3, target, topk=(1, 5))
        else:
            preca1, preca5 = accuracy(output_now_a, target, topk=(1, 5))
            precb1, precb5 = accuracy(output_now_b, target, topk=(1, 5))
            precc1, precc5 = accuracy(output_now_c, target, topk=(1, 5))
        if epoch > 1:
            train_singletopa1.update(preca1.item(), now_data1.size(0))
            train_singletopb1.update(precb1.item(), now_data1.size(0))
            train_singletopc1.update(precc1.item(), now_data1.size(0))
            train_emtop1.update(precem1.item(), now_data1.size(0))
        else:
            train_singletopa1.update(preca1.item(), now_data1.size(0))
            train_singletopb1.update(precb1.item(), now_data1.size(0))
            train_singletopc1.update(precc1.item(), now_data1.size(0))

        pre_data_now = now_data2, target
        now_pre = [pre_data_now, (output_now_a + output_now_b + output_now_c) / 3]
        optimizer_now.zero_grad()
        optimizer_loss.zero_grad()
        loss.backward()
        optimizer_now.step()
        optimizer_loss.step()

    if epoch > 1:
        model_quick_loss.load_state_dict(torch.load('./result/quicklosscheckpoint.pth.tar'))
    return train_losses, train_singletopa1, train_singletopb1, train_singletopc1, train_emtop1, now_pre


def loss_training_fun(out_all, args, get_loss_module):
    [output_slow_loss, output_now_a, output_now_b, output_now_c, output_pre_slow, pre_output_now, output_pre_now_a,
     output_pre_now_b, output_pre_now_c] = out_all
    loss_quick_a = F.kl_div(F.log_softmax(output_pre_now_a / args.temp, dim=1),
                            F.softmax(pre_output_now.detach() / args.temp, dim=1),
                            reduction="batchmean") * args.temp * args.temp
    loss_quick_b = F.kl_div(F.log_softmax(output_pre_now_b / args.temp, dim=1),
                            F.softmax(pre_output_now.detach() / args.temp, dim=1),
                            reduction="batchmean") * args.temp * args.temp
    loss_quick_c = F.kl_div(F.log_softmax(output_pre_now_c / args.temp, dim=1),
                            F.softmax(pre_output_now.detach() / args.temp, dim=1),
                            reduction="batchmean") * args.temp * args.temp
    loss_slow_a = F.kl_div(F.log_softmax(output_pre_now_a / args.temp, dim=1),
                           F.softmax(output_pre_slow.detach() / args.temp, dim=1),
                           reduction="batchmean") * args.temp * args.temp
    loss_slow_b = F.kl_div(F.log_softmax(output_pre_now_b / args.temp, dim=1),
                           F.softmax(output_pre_slow.detach() / args.temp, dim=1),
                           reduction="batchmean") * args.temp * args.temp
    loss_slow_c = F.kl_div(F.log_softmax(output_pre_now_c / args.temp, dim=1),
                           F.softmax(output_pre_slow.detach() / args.temp, dim=1),
                           reduction="batchmean") * args.temp * args.temp
    loss_slow_loss_a = F.kl_div(F.log_softmax(output_now_a / args.temp, dim=1),
                                F.softmax(output_slow_loss.detach() / args.temp, dim=1),
                                reduction="batchmean") * args.temp * args.temp
    loss_slow_loss_b = F.kl_div(F.log_softmax(output_now_b / args.temp, dim=1),
                                F.softmax(output_slow_loss.detach() / args.temp, dim=1),
                                reduction="batchmean") * args.temp * args.temp
    loss_slow_loss_c = F.kl_div(F.log_softmax(output_now_c / args.temp, dim=1),
                                F.softmax(output_slow_loss.detach() / args.temp, dim=1),
                                reduction="batchmean") * args.temp * args.temp

    loss_all = [loss_quick_a, loss_quick_b, loss_quick_c, loss_slow_a, loss_slow_b, loss_slow_c, loss_slow_loss_a,
                loss_slow_loss_b, loss_slow_loss_c]
    loss_result = get_loss_module(loss_all)
    return loss_result


def test(test_loader, model_now, criterion, epoch):
    test_losses = AverageMeter()
    test_singletopa1 = AverageMeter()
    test_singletopb1 = AverageMeter()
    test_singletopc1 = AverageMeter()
    test_emtop1 = AverageMeter()

    model_now.eval()

    for i, (img, target) in enumerate(test_loader, start=1):
        img = img.cuda()
        target = target.cuda()

        with torch.no_grad():
            output_now_a, output_now_b, output_now_c = model_now(img)

        loss = (criterion(output_now_a, target) + criterion(output_now_b, target) + criterion(output_now_c, target)) / 3

        if epoch > 1:
            preca1, preca5 = accuracy(output_now_a, target, topk=(1, 5))
            precb1, precb5 = accuracy(output_now_b, target, topk=(1, 5))
            precc1, precc5 = accuracy(output_now_c, target, topk=(1, 5))
            precem1, precem5 = accuracy((output_now_a + output_now_b + output_now_c) / 3, target, topk=(1, 5))
        else:
            preca1, preca5 = accuracy(output_now_a, target, topk=(1, 5))
            precb1, precb5 = accuracy(output_now_b, target, topk=(1, 5))
            precc1, precc5 = accuracy(output_now_c, target, topk=(1, 5))
        if epoch > 1:
            test_singletopa1.update(preca1.item(), img.size(0))
            test_singletopb1.update(precb1.item(), img.size(0))
            test_singletopc1.update(precc1.item(), img.size(0))
            test_emtop1.update(precem1.item(), img.size(0))
        else:
            test_singletopa1.update(preca1.item(), img.size(0))
            test_singletopb1.update(precb1.item(), img.size(0))
            test_singletopc1.update(precc1.item(), img.size(0))
        test_losses.update(loss.item(), img.size(0))
    return test_losses, test_singletopa1, test_singletopb1, test_singletopc1, test_emtop1


def adjust_learning_rate(optimizer, epoch, epochs):
    if epoch < int(epochs * (5 / 8)):
        lr = 0.1
    elif epoch < int(epochs * (3 / 4)):
        lr = 0.1 * 0.1
    elif epoch < int(epochs * (7 / 8)):
        lr = 0.1 * 0.01
    else:
        lr = 0.1 * 0.001
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


if __name__ == '__main__':
    base_main(args)
