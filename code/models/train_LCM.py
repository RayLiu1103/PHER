import argparse
import os
import random
import sys
import time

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
from modules.LCM import LargeConceptModel as LCM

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

parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--LCM_lr', type=float, default=0.001)
parser.add_argument('--TLT_lr', type=float, default=0.001)
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--top_k', type=int, default=20)

parser.add_argument('--train_top_k', type=int, default=200)
parser.add_argument('--epochs', type=int, default=1000)
parser.add_argument('--eval', type=bool, default=False)
parser.add_argument('--max_step_size', type=int, default=5)
parser.add_argument('--beams', type=int, default=5)
parser.add_argument('--LCM_seeds', type=int, default=1)
parser.add_argument('--LCM_input_dim', type=int, default=128)
parser.add_argument('--LCM_output_dim', type=int, default=128)
parser.add_argument('--LCM_concept_dim', type=int, default=256)
parser.add_argument('--rl_search', type=bool, default=False)
parser.add_argument('--mode', type=str, choices=['train_lcm','finetune_tlt'], default='train_lcm')
args = parser.parse_args()



def TLT_train(train_queue, LCM_model, TLT_model, TLT_optimizer, eos):

    LCM_model.eval()

    TLT_ce = AvgrageMeter()
    TLT_acc_ = AvgrageMeter()
    TLT_f1_ = AvgrageMeter()
    TLT_model.train()

    for step, sample in enumerate(train_queue):
        encoder_input = sample['input'].cuda(TLT_model.gpu)
        TLT_optimizer.zero_grad()

        eos_batches = encoder_input.data.eq(eos)
        eos_batches = ~eos_batches.cpu()
        label = encoder_input[eos_batches]

        feat_emd = TLT_model.generate_feat_emb(encoder_input)

        with torch.no_grad():
            lcm_output = LCM_model.forward(feat_emd)

        tlt_output = TLT_model.infer(lcm_output.detach())
        tlt_valid_output = tlt_output[eos_batches]
        tlt_loss = F.cross_entropy(tlt_valid_output, label)     # token level transformer loss

        tlt_loss.backward()
        TLT_optimizer.step()

        # TLT training process report
        pred = torch.max(tlt_valid_output, -1)[1].view(-1)
        acc = accuracy_score(label.cpu().numpy(), pred.cpu().numpy())
        f1 = f1_score(label.cpu().numpy(), pred.cpu().numpy(), average='macro')
        n = encoder_input.size(0)
        TLT_ce.update(tlt_loss.data, n)
        TLT_f1_.update(f1, n)
        TLT_acc_.update(acc, n)
    return TLT_ce.avg, TLT_f1_.avg, TLT_acc_.avg

def TLT_valid(queue, TLT_model, LCM_model, eos):

    TLT_ce = AvgrageMeter()
    TLT_acc_ = AvgrageMeter()
    TLT_f1_ = AvgrageMeter()

    TLT_model.eval()
    LCM_model.eval()
    with torch.no_grad():
        for step, sample in enumerate(queue):
            encoder_input = sample['input'].cuda(TLT_model.gpu)
            eos_batches = encoder_input.data.eq(eos)
            eos_batches = ~eos_batches.cpu()
            label = encoder_input[eos_batches]

            feat_emd = TLT_model.generate_feat_emb(encoder_input)
            lcm_output = LCM_model.forward(feat_emd)

            tlt_output = TLT_model.infer(lcm_output.detach())
            tlt_valid_output = tlt_output[eos_batches]
            tlt_loss = F.cross_entropy(tlt_valid_output, label)

            pred = torch.max(tlt_valid_output, -1)[1].view(-1)
            acc = accuracy_score(label.cpu().numpy(), pred.cpu().numpy())
            f1 = f1_score(label.cpu().numpy(), pred.cpu().numpy(), average='macro')

            n = encoder_input.size(0)
            TLT_ce.update(tlt_loss.data, n)
            TLT_f1_.update(f1, n)
            TLT_acc_.update(acc, n)
        return TLT_ce.avg, TLT_f1_.avg, TLT_acc_.avg

def LCM_train(train_queue, LCM_model, LCM_optimizer, TLT_model):
    LCM_mse = AvgrageMeter()
    LCM_model.train()
    TLT_model.eval()

    for step, sample in enumerate(train_queue):
        encoder_input = sample['input'].cuda(TLT_model.gpu)
        sequence_length_list = sample['opt_length']



        LCM_optimizer.zero_grad()

        with torch.no_grad():
            feat_emd = TLT_model.generate_feat_emb(encoder_input)

        lcm_output = LCM_model.forward(feat_emd, encoder_input, sequence_length_list)

        lcm_loss = F.mse_loss(lcm_output, feat_emd)  # concept level loss
        lcm_loss.backward()
        torch.nn.utils.clip_grad_norm_(LCM_model.parameters(), 5.0)
        LCM_optimizer.step()

        n = encoder_input.size(0)
        LCM_mse.update(lcm_loss, n)

    return LCM_mse.avg

def LCM_valid(queue, TLT_model, LCM_model):

    LCM_mse = AvgrageMeter()
    LCM_model.eval()
    TLT_model.eval()
    with torch.no_grad():
        for step, sample in enumerate(queue):
            encoder_input = sample['input'].cuda(TLT_model.gpu)
            sequence_length_list  = sample['opt_length']

            feat_emd = TLT_model.generate_feat_emb(encoder_input)

            lcm_output = LCM_model.forward(feat_emd, encoder_input, sequence_length_list)

            lcm_loss = F.mse_loss(lcm_output, feat_emd)  # concept level loss

            n = encoder_input.size(0)
            LCM_mse.update(lcm_loss,n)

            return LCM_mse.avg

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
    TLT_model = TLT(fe, args)
    LCM_model = LCM(args.LCM_input_dim, args.LCM_output_dim, fe.ds_size, args.LCM_concept_dim)
    train_queue = dm.train_dataloader()
    valid_queue = dm.val_dataloader()

    TLT_model.load_state_dict(torch.load(f'{base_path}/history/{args.task_name}/TLT/TLT.model_dict'))

    TLT_model = TLT_model.cuda(device)
    LCM_model = LCM_model.cuda(device)

    TLT_optimizer = torch.optim.Adam(TLT_model.parameters(), lr=args.TLT_lr)
    LCM_optimizer = torch.optim.Adam(LCM_model.parameters(), lr=args.LCM_lr)

    tlt_model_save_path = f'{base_path}/history/{fe.task_name}/TLT/'
    tlt_log_file = tlt_model_save_path + "finetunning_log.txt"
    os.makedirs(tlt_model_save_path, exist_ok=True)

    lcm_model_save_path = f'{base_path}/history/{fe.task_name}/LCM/'
    lcm_log_file = lcm_model_save_path + "training_log.txt"
    os.makedirs(lcm_model_save_path, exist_ok=True)

    if args.mode == 'train_lcm':
        with open(lcm_log_file, "w") as f:
            f.write("Training Log\n")
            f.write("=" * 50 + "\n")
        info('Training Large Concept Model')
        # Large concept model training loop
        start_time = time.time()
        for epoch in range(1, args.epochs + 1):
            epoch_start_time = time.time()
            LCM_mse = LCM_train(train_queue, LCM_model, LCM_optimizer, TLT_model)
            log_message = "epoch {:04d} LCM train mse loss {:.6f}".format(epoch, LCM_mse)

            if epoch % 5 == 0 or epoch == 1:
                epoch_time = time.time() - epoch_start_time
                log_message += " | training_time: {:.2f}s".format(epoch_time)
                info(log_message)
            with open(lcm_log_file, "a") as f:
                f.write(log_message + "\n")

            if epoch % 10 == 0 or epoch == 1:
                valid_LCM_mse = LCM_valid(valid_queue, TLT_model, LCM_model)
                eval_message = "Evaluation on valid data\n"
                eval_message += "epoch {:04d} LCM valid mse loss {:.6f}".format(epoch, valid_LCM_mse)
                info(eval_message)
                with open(lcm_log_file, "a") as f:
                    f.write(eval_message + "\n")
                    f.write(f'Train {epoch} epochs in {time.time() - start_time}s' + "\n")

                torch.save(LCM_model.state_dict(), os.path.join(lcm_model_save_path, f'LCM_epoch{epoch}_{valid_LCM_mse}.model_dict'))
        total_training_time = time.time() - start_time
        info("Total Training Time: {:.2f}s".format(total_training_time))
        with open(lcm_log_file, "a") as f:
            f.write("=" * 50 + "\n")
            f.write("Total Training Time: {:.2f}s\n".format(total_training_time))


    elif args.mode == 'finetune_tlt':
        with open(tlt_log_file, "w") as f:
            f.write("Finetunning Log\n")
            f.write("=" * 50 + "\n")

        LCM_model.load_state_dict(torch.load(f'{base_path}/history/{args.task_name}/LCM/LCM.model_dict'))
        info('Fine-tuning Token Level Model')
        # Token level transformer finetune loop
        start_time = time.time()
        for epoch in range(1, args.epochs + 1):
            epoch_start_time = time.time()
            TLT_ce, TLT_f1_, TLT_acc_ = TLT_train(train_queue, LCM_model, TLT_model, TLT_optimizer, eos=fe.vocab_size)
            log_message ="epoch {:04d} TLT train loss {:.6f} TLT accuracy {:.6f} TLT f1_score {:.6f}".format(epoch, TLT_ce, TLT_acc_, TLT_f1_)

            if epoch % 5 == 0 or epoch == 1:
                epoch_time = time.time() - epoch_start_time
                log_message += " | training_time: {:.2f}s".format(epoch_time)
                info(log_message)
            with open(tlt_log_file, "a") as f:
                f.write(log_message + "\n")

            if epoch % 10 == 0 or epoch == 1:
                valid_TLT_ce, valid_TLT_f1_, valid_TLT_acc_ = TLT_valid(valid_queue, TLT_model, LCM_model,eos=fe.vocab_size)
                eval_message = "Evaluation on valid data\n"
                eval_message += "epoch {:04d} TLT valid loss {:.6f} TLT accuracy {:.6f} TLT f1_score {:.6f}".format(epoch, valid_TLT_ce, valid_TLT_acc_, valid_TLT_f1_)
                info(eval_message)
                with open(tlt_log_file, "a") as f:
                    f.write(eval_message + "\n")
                    f.write(f'Finetune {epoch} epochs in {time.time() - start_time}s' + "\n")
                torch.save(TLT_model.state_dict(), os.path.join(tlt_model_save_path, f'TLT_epoch{epoch}_{valid_TLT_f1_}_fine-tune.model_dict'))
        total_training_time = time.time() - start_time
        info("Total Finetunning Time: {:.2f}s".format(total_training_time))

        with open(tlt_log_file, "a") as f:
            f.write("=" * 50 + "\n")
            f.write("Total Finetunning Time: {:.2f}s\n".format(total_training_time))

if __name__ == '__main__':
    task_list = [
        'airfoil',
        'amazon_employee',
        'ap_omentum_ovary',
        'lymphography',
        'housing_boston',
        'german_credit',
        'messidor_features',
        'openml_586',
        'openml_589',
        'openml_607',
        'openml_616', 'openml_618',
        'openml_620',
        'spectf',
        'ionosphere',
        'pima_indian',
        'openml_637',
        'ap_omentum_ovary',
        'wine_red', 'wine_white',
        'higgs',
        'uci_credit_card',
        'svmguide3',
        'spam_base',
        'minist_fashion'
    ]

    for task in task_list:

        args.task_name = task
        if args.task_name == 'spam_base':
            args.batch_size = 64

##################################################
        args.mode = 'finetune_tlt' # fine-tune mode
##################################################

        main()

