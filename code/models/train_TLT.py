import argparse
import os
import random
import sys
sys.path.append('..')
import numpy as np
import torch
from modules.TLT import TokenLevelTransformer as TLT
from torch.backends import cudnn
import torch.nn.functional as F
from utils.utils_meter import AvgrageMeter, count_parameters_in_MB
from sklearn.metrics import accuracy_score, f1_score
from utils.feature_env import base_path
from utils.logger import info
from utils.dataset import DenoiseDataModule
import time

parser = argparse.ArgumentParser()
parser.add_argument('--task_name', type=str, choices=['airfoil', 'amazon_employee',
                                                      'ap_omentum_ovary', 'german_credit',
                                                      'higgs', 'housing_boston', 'ionosphere',
                                                      'lymphography', 'messidor_features', 'openml_620',
                                                      'pima_indian', 'spam_base', 'spectf', 'svmguide3',
                                                      'uci_credit_card', 'wine_red', 'wine_white', 'openml_586',
                                                      'openml_589', 'openml_607', 'openml_616', 'openml_618',
                                                      'openml_637'], default='spectf')
parser.add_argument('--mask_whole_op_p', type=float, default=0.0)
parser.add_argument('--mask_op_p', type=float, default=0.0)
parser.add_argument('--disorder_p', type=float, default=0.0)
parser.add_argument('--num', type=int, default=10)

parser.add_argument('--new_gen', type=int, default=200)

parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--top_k', type=int, default=20)

parser.add_argument('--train_top_k', type=int, default=200)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--eval', type=bool, default=False)
parser.add_argument('--max_step_size', type=int, default=5)
parser.add_argument('--rl_search', type=bool, default=False)
args = parser.parse_args()

def TLT_train(train_queue, model, optimizer, eos):

    ce = AvgrageMeter()
    acc_ = AvgrageMeter()
    f1_ = AvgrageMeter()
    model.train()
    for step, sample in enumerate(train_queue):
        encoder_input = sample['input'].cuda(model.gpu)
        optimizer.zero_grad()

        eos_batches = encoder_input.data.eq(eos)
        eos_batches = ~eos_batches.cpu()
        label = encoder_input[eos_batches]

        feat_emd, output = model.forward(encoder_input)
        valid_output = output[eos_batches]
        loss = F.cross_entropy(valid_output, label) # ce loss
        loss.backward()
        optimizer.step()


        pred = torch.max(valid_output, -1)[1].view(-1)
        acc = accuracy_score(label.cpu().numpy(), pred.cpu().numpy())
        f1 = f1_score(label.cpu().numpy(), pred.cpu().numpy(), average='macro')

        n = encoder_input.size(0)
        ce.update(loss.data, n)
        f1_.update(f1, n)
        acc_.update(acc, n)
    return ce.avg, f1_.avg, acc_.avg

def TLT_valid(queue, model, eos):
    ce = AvgrageMeter()
    acc_ = AvgrageMeter()
    f1_ = AvgrageMeter()
    with torch.no_grad():
        model.eval()
        for step, sample in enumerate(queue):
            encoder_input = sample['input'].cuda(model.gpu)
            eos_batches = encoder_input.data.eq(eos)
            eos_batches = ~eos_batches.cpu()
            label = encoder_input[eos_batches]

            feat_emd, output = model.forward(encoder_input)
            valid_output = output[eos_batches]
            loss = F.cross_entropy(valid_output, label)

            pred = torch.max(valid_output, -1)[1].view(-1)
            acc = accuracy_score(label.cpu().numpy(), pred.cpu().numpy())
            f1 = f1_score(label.cpu().numpy(), pred.cpu().numpy(), average='macro')

            n = encoder_input.size(0)
            ce.update(loss.data, n)
            f1_.update(f1, n)
            acc_.update(acc, n)

        return ce.avg, f1_.avg, acc_.avg

def main():
    if not torch.cuda.is_available():
        info('No GPU found!')
        sys.exit(1)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    cudnn.enabled = True
    cudnn.benchmark = False
    cudnn.deterministic = True
    device = int(args.gpu)
    info(f"Args = {args}")
    dm = DenoiseDataModule(args)
    fe = dm.fe
    model = TLT(fe, args)
    train_queue = dm.train_dataloader()
    valid_queue = dm.val_dataloader()

    model = model.cuda(device)

    info('Training Token Level Transformer')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model_save_path = f'{base_path}/history/{fe.task_name}/TLT/'
    log_file = model_save_path + "training_log.txt"
    os.makedirs(model_save_path, exist_ok=True)

    with open(log_file, "w") as f:
        f.write("Training Log\n")
        f.write("=" * 50 + "\n")

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        loss, f1, acc = TLT_train(train_queue, model, optimizer, eos=fe.vocab_size)
        log_message = "epoch {:04d} train loss {:.6f} accuracy {:.6f} f1_score {:.6f}".format(epoch, loss, acc, f1)

        if epoch % 5 == 0 or epoch == 1:
            epoch_time = time.time() - epoch_start_time
            log_message += " | training_time: {:.2f}s".format(epoch_time)
            info(log_message)
        with open(log_file, "a") as f:
            f.write(log_message + "\n")

        if epoch % 10 == 0 or epoch == 1:
            valid_loss, valid_f1, valid_acc = TLT_valid(valid_queue, model, eos=fe.vocab_size)
            eval_message = "Evaluation on valid data\n"
            eval_message += "epoch {:04d} valid loss {:.6f} accuracy {:.6f} f1_score {:.6f}".format(epoch, valid_loss,
                                                                                                    valid_acc, valid_f1)
            info(eval_message)
            with open(log_file, "a") as f:
                f.write(eval_message + "\n")
                f.write(f'Train {epoch} epochs in {time.time() - start_time}s' + "\n")
            torch.save(model.state_dict(), os.path.join(model_save_path, f'TLT_epoch{epoch}_{valid_f1:.4f}.model_dict'))

    total_training_time = time.time() - start_time
    info("Total Training Time: {:.2f}s".format(total_training_time))

    with open(log_file, "a") as f:
        f.write("=" * 50 + "\n")
        f.write("Total Training Time: {:.2f}s\n".format(total_training_time))
if __name__ == '__main__':

    task_list = [
                  'airfoil',
                  'amazon_employee',
                  'ap_omentum_ovary',
                  'lymphography',
                  'housing_boston',
                  'german_credit',
                   'ionosphere',
                   'messidor_features', 'openml_586',
                  'openml_589', 'openml_607', 'openml_616',
                  'openml_618',
                  'openml_620',
                  'spectf',
                  'openml_637',
                  'pima_indian',
                  'spam_base',
                  'svmguide3',
                  'wine_red', 'wine_white',
                  'ap_omentum_ovary',
                  'higgs',
                  'uci_credit_card'
                  'minist_fashion'
                  ]

    for task in task_list:
        args.task_name = task
        # if args.task_name == 'ap_omentum_ovary':
        #     args.batch_size = 8
        # if args.task_name == 'minist_fashion':
        #     args.batch_size = 128
        main()


