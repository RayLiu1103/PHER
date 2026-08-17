
import argparse
import os
import random
import sys
import time

import pandas as pd
import tqdm

sys.path.append('..')
import numpy as np
import torch
from modules.TLT import TokenLevelTransformer as TLT
from torch.backends import cudnn
import torch.nn.functional as F
from utils.utils_meter import AvgrageMeter, count_parameters_in_MB
from utils.feature_env import base_path
from utils.logger import info, error
from utils.dataset import DenoiseDataModule
from modules.LCM import LargeConceptModel as LCM
from utils.tools import feature_state_generation_des
from modules.PPO import PPO
from utils.Record import TransformationRecord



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
parser.add_argument('--epoch', type=int, default=10)
parser.add_argument('--eval', type=bool, default=False)
parser.add_argument('--max_step_size', type=int, default=100)
parser.add_argument('--beams', type=int, default=5)
parser.add_argument('--LCM_seeds', type=int, default=1)
parser.add_argument('--LCM_input_dim', type=int, default=128)

parser.add_argument('--LCM_output_dim', type=int, default=128)
parser.add_argument('--LCM_concept_dim', type=int, default=256)
parser.add_argument('--PPO_state_dim', type=int, default=49)
parser.add_argument('--PPO_action_dim', type=int, default=128)
parser.add_argument('--ppo_hidden_size', type=int, default=256)
parser.add_argument('--lr_actor', type=float, default=0.0003)
parser.add_argument('--lr_critic', type=float, default=0.001)
parser.add_argument('--eps_clip', type=float, default=0.2)
parser.add_argument('--gamma', type=float, default=0.99)
parser.add_argument('--search_step', type=int, default=1000)
parser.add_argument('--reward_tradeoff', type=int, default=0.9)
parser.add_argument('--rl_search', type=bool, default=True)

args = parser.parse_args()




def get_reward(dfs, fe, epoch, epoches):
    reward_list = torch.empty(args.top_k, 1)
    print(f'{epoch}/{epoches} trajectroy collecting....')
    i = 0
    for df in dfs:
        reward = fe.get_performance(df)
        reward_list[i] = reward
        i += 1
    print(f'{epoch}/{epoches}trajectroy collected!!!')
    print(len(reward_list), reward_list.shape)
    return reward_list
def get_record_df(test_data):
    cols_gen = list(test_data.columns[:-1])
    final_cols = []
    data = []
    for index, i in enumerate(cols_gen):
        if final_cols.__contains__(i):
            continue
        else:
            final_cols.append(i)
            data.append(test_data.iloc[:, index])
    data.append(test_data.iloc[:, -1])
    final_cols.append('label')
    final_ds = pd.concat(data, axis=1)
    final_ds.columns = final_cols
    return final_ds


def get_valid_seq(sequence, eos_mask):
    seqs = []
    for inputs, eos_mask in zip(sequence, eos_mask):
        valid_input = inputs[eos_mask]
        record_ = TransformationRecord.tensor_to_op_seq(valid_input)
        seqs.append(record_)
    return seqs

def generate_states(seqs, fe):
    # input: selection list
    states = []
    dfs = []
    count = 0
    for record in seqs:
        test_data = record.op(fe.test.copy(), with_original=True)
        final_df = get_record_df(test_data)

        state_emb = feature_state_generation_des(final_df) # (batch, 7*7) -> statistics column by column and row by row
        states.append(state_emb)
        dfs.append(final_df)
    return dfs, torch.cat(states, dim=0)

def model_infer(queue, ppo, tlt_model, lcm_model,fe):
    tlt_model.eval()
    lcm_model.eval()
    ppo.eval()
    with torch.no_grad():
        for i, sample in enumerate(queue):
            # encoder_input = sample['input']
            encoder_input = sample['input'].cuda(tlt_model.gpu)
            seq_len_list = sample['opt_length']
            eos_batches = encoder_input.data.eq(fe.vocab_size)
            eos_batches = ~eos_batches.cpu()

            valid_seq = get_valid_seq(encoder_input, eos_batches)

            _, state_emb = generate_states(valid_seq, fe)

            action = ppo.select_action(state_emb)

            feat_emd = tlt_model.generate_feat_emb(encoder_input)
            concept_emb, sep_embed, index_map, mask_sep = lcm_model.generate_concept_embedding(feat_emd, encoder_input, seq_len_list)
            new_concept_emb = action + concept_emb
            new_feat_emb = lcm_model.infer(new_concept_emb, sep_embed, index_map, mask_sep)
            new_output = tlt_model.infer(new_feat_emb)
            pred = torch.max(new_output, -1)[1]
            generated_seq = get_valid_seq(pred, eos_batches)
    return generated_seq


def ppo_search(queue,ppo,tlt_model,lcm_model, epoches, fe, dm, reward_weight):
    tlt_model.eval()
    lcm_model.eval()
    ppo_log_file = os.path.join(base_path, 'history', fe.task_name, 'ppo', 'ppo_training.txt')
    os.makedirs(os.path.dirname(ppo_log_file), exist_ok=True)
    with open(ppo_log_file, "w") as f:
        f.write("PPO Training Summary Log\n")
        f.write("=" * 50 + "\n")


    start_time = time.time()

    for epoch in range(epoches):
        epoch_start_time = time.time()
        for i, sample in enumerate(queue):


            encoder_input = sample['input'].cuda(tlt_model.gpu)
            performance = sample['performance']
            seq_len_list = sample['opt_length']

            eos_batches = encoder_input.data.eq(fe.vocab_size)
            eos_batches = ~eos_batches.cpu()

            valid_seq = get_valid_seq(encoder_input, eos_batches)

            _, state_emb = generate_states(valid_seq, fe)

            action = ppo.select_action(state_emb)

            with torch.no_grad():
                feat_emd = tlt_model.generate_feat_emb(encoder_input)
                concept_emb, sep_embed, index_map, mask_sep = lcm_model.generate_concept_embedding(feat_emd, encoder_input, seq_len_list)
                new_concept_emb = action + concept_emb
                new_feat_emb = lcm_model.infer(new_concept_emb, sep_embed, index_map, mask_sep)
                new_output = tlt_model.infer(new_feat_emb)
                pred = torch.max(new_output, -1)[1]
            generated_seq = get_valid_seq(pred, eos_batches)
            dfs, _ = generate_states(generated_seq, fe)
          
            valid_len = (generated_seq != fe.vocab_size).sum().item()
            max_len = generated_seq.size(1)  
          
            length_score = - valid_len / max_len
            perf_improvement = new_perf - performance
          
            new_state_reward = get_reward(dfs, fe, epoch, epoches)
            reward = reward_weight * perf_improvement + (1 - reward_weight) * length_score
            ppo.buffer.rewards.append(reward)

        ppo.update()

        ppo_train_time = time.time() - epoch_start_time
        ppo_train_end_time = time.time()
        log_message = "epoch {:04d} ppo training time {:.2f}s".format(epoch, ppo_train_time)
        with open(ppo_log_file, "a") as f:
            f.write(log_message + "\n")


        new_selection = []
        predict_step_size = 0

    while len(new_selection) < args.new_gen:
        predict_step_size += 1
        info('Generate new architectures with step size {:d}'.format(predict_step_size))
        new_records = model_infer(queue, ppo, tlt_model, lcm_model, fe)
        if predict_step_size > args.max_step_size:
            break

        for record in new_records:
            if record not in new_selection:
                new_selection.append(record)
                info(f'gen {record.valid}: {len(record.ops)}/{len(record.input_ops)}')
                info(f'{len(new_selection)} new choice generated now', )
    best_df = None
    best_optimal = -1000
    previous_optimal = dm.fe.best_grfg
    info(f'the previous best performance for this task is {previous_optimal}')
    count = 0
    counter = 0
    for record in tqdm.tqdm(new_selection, desc="Generate the new feature set"):
        if not record.valid:
            count += 1
            info(f'invalid percentage as : {count}/{len(new_selection)}')
            continue
        test_data = record.op(fe.test.copy(), with_original=True)
        final_df = get_record_df(test_data)
        try:
            result = fe.get_performance(final_df)
            if result > best_optimal:
                best_optimal = result
                best_df = final_df
                info(f'found best performance on {dm.fe.task_name} : {best_optimal}')
                # info(f'the column is {final_df.columns}')
        except Exception as e:
            error(f'something wrong with this feature set, e.g., Nan or Inf. Error message: {str(e)}')

            final_df.to_csv(
                path_or_buf=f'{base_path}/history/{fe.task_name}/ppo/wrong_feature_set{counter}.csv',
                index=False,
            )
            counter += 1
    ppo_inference_time = time.time() - ppo_train_end_time

    save_path = os.path.join(
        base_path, 'history', fe.task_name, 'ppo', f'{epoch:04d}'
    )
    os.makedirs(save_path, exist_ok=True)

    with open(os.path.join(save_path, 'training_inference_time.txt'), 'w') as f:
        f.write(f'Training Time: {ppo_train_time:.2f}s\n')
        f.write(f'Inference Time: {ppo_inference_time:.2f}s\n')

    with open(ppo_log_file, "a") as f:
        f.write(f"epoch: {epoch:04d}\n")
        f.write(f"training time: {ppo_train_time:.2f}s\n")
        f.write(f"inference time: {ppo_inference_time:.2f}s\n")
        f.write(f"best test performance: {best_optimal * 100}%\n\n")

    new_save_path = os.path.join(save_path, f'{args.ppo_hidden_size}_{args.eps_clip}_{args.reward_tradeoff}_{best_optimal * 100}')
    os.makedirs(new_save_path, exist_ok=True)
    opt_path_test = os.path.join(new_save_path, 'best-ppo-results.hdf')

    best_df.to_hdf(opt_path_test,key='ppo')
    ppo_save_path = os.path.join(new_save_path, 'ppo.model_dict')
    ppo.save(ppo_save_path)

    info(f'found best performance on {dm.fe.task_name} : {best_optimal}')

    print("--------------------------------------------------------------------------------------------")
    print("saving model at : " + ppo_save_path)
    print("--------------------------------------------------------------------------------------------")

    flag = False
    return flag

def main():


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
    ppo_agent = PPO(args.PPO_state_dim, args.PPO_action_dim, args.PPO_action_dim, args.lr_actor, args.lr_critic,
                    args.gamma, args.search_step, args.eps_clip)


    infer_queue = dm.infer_dataloader()

    TLT_model.load_state_dict(torch.load(f'{base_path}/history/{args.task_name}/TLT/TLT_fine-tune.model_dict', map_location=torch.device('cpu')))
    LCM_model.load_state_dict(torch.load(f'{base_path}/history/{args.task_name}/LCM/LCM.model_dict', map_location=torch.device('cpu')))



    TLT_model = TLT_model.cuda(device)
    LCM_model = LCM_model.cuda(device)
    ppo_agent = ppo_agent.cuda(device)
    flag = ppo_search(infer_queue, ppo_agent, TLT_model, LCM_model, args.epoch, fe, dm, args.reward_tradeoff)

if __name__ == '__main__':

    search_list = [
                'ionosphere',
                'openml_637',
                'higgs',
                'spam_base',
                'svmguide3',
                'ap_omentum_ovary',
                'airfoil'
                ]

    for task in search_list:

        args.task_name = task
        flag = main()

