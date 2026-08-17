import math
from typing import List

import numpy
import torch
import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import BartTokenizer

from Record import TransformationRecordList
from feature_env import TransformationFeatureEvaluator
class DenoiseDataModule:
    def __init__(self, args):
        # all length
        self.fe = TransformationFeatureEvaluator(args.task_name, rec_length_strategy='length', percentage=0.95,
                                             from_scratch=False)


        r_list = list(self.fe.records.r_list)

        if args.rl_search == True:
            self.infer_dataset = DenoiseDataset(r_list=r_list, fe=self.fe, num=0, minmax=False, top=args.top_k,
                                                train=False)
        else:
            self.train_dataset = DenoiseDataset(r_list=r_list, fe=self.fe, num=args.num, top=args.train_top_k)

            self.val_dataset = DenoiseDataset(r_list=r_list, fe=self.fe, num=args.num,top=args.top_k, train=False)

            # self.infer_dataset = DenoiseDataset(r_list=r_list, fe=self.fe, num=0, minmax=False, top=args.top_k, train=False)

        self.batch_size = args.batch_size

    def train_dataloader(self):
        loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, pin_memory=True, drop_last=False, num_workers=0)
        return loader

    def val_dataloader(self):
        loader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, pin_memory=True, drop_last=False, num_workers=0)
        return loader

    def infer_dataloader(self):
        loader = DataLoader(self.infer_dataset, batch_size=self.batch_size, shuffle=False, pin_memory=True, drop_last=False, num_workers=0)
        return loader

class DenoiseDataset(Dataset):
    def __init__(self, r_list, fe, num=10, minmax=True, top=None, train=True):
        self.num = num
        self.max_seq_length = fe.ds_size
        self.vocab_size = fe.vocab_size
        self.original_records = list(r_list)
        self.operation_list = []  # for normal mask
        self.ops_list = []  # store the split ops [for permuatation and specific mask]
        self.performance_list = []  # store the truth label
        self.length_op_list = []
        self.train = train
        performance_list = []

        for record in self.original_records:
            performance_list.append(record.performance)

        if top is not None:
            _, indices = torch.topk(torch.tensor(performance_list), top, dim=0)
        else:
            indices = range(len(performance_list))
        performance_list = []

        for indice in tqdm.tqdm(indices, desc='denoise data gen'):
            record = self.original_records[indice]
            self.ops_list.append(record.ops)
            performance_list.append(record.performance)
            self.operation_list.append(record.operation)
            tmp = []
            for op_ in record.ops:
                tmp.append(len(op_))
            self.length_op_list.append(tmp)
            if num > 1:
                all, p = record.get_permutated_ops(num)
                for ops_, p_ in zip(all, p):
                    self.ops_list.append(ops_)
                    performance_list.append(p_)
                    source_seq = []
                    for i in ops_:
                        source_seq.extend([str(j) for j in i])
                        source_seq.append('4')
                    source_seq = source_seq[:-1]
                    self.operation_list.append(source_seq)
                    tmp = []
                    for op_ in ops_[:-1]:
                        tmp.append(len(op_))
                    self.length_op_list.append(tmp)


        if minmax:
            min_val = min(performance_list)
            max_val = max(performance_list)
            self.original_performance = performance_list.copy()
            if min_val == max_val:
                self.performance_list = [[1] * len(performance_list)]
            self.performance_list = [[(i - min_val) / (max_val - min_val)] for i in performance_list]
        else:
            self.original_performance = [[i] for i in performance_list]
            self.performance_list = self.original_performance.copy()

        self.item_list = []

        max_len = max(len(sublist) for sublist in self.length_op_list)
        self.padded_length_op_list = [
            sublist + [1] * (max_len - len(sublist))
            for sublist in self.length_op_list
        ]

        for i in tqdm.tqdm(range(len(self)), desc="Processing items"):
            self.item_list.append(self.process_item(i))

    def __getitem__(self, item):
        return self.item_list[item]

    def process_item(self, item):
        original_seq = [str(i) for i in self.operation_list[item]]
        original_ops = self.ops_list[item]
        original_p = self.performance_list[item]
        ops = original_ops.copy()

        source_seq = []
        for i in ops:
            source_seq.extend([str(j) for j in i])
            source_seq.append('4')
        source_seq = source_seq[:-1]
        # print(original_seq,source_seq)
        # print(len(original_seq),len(source_seq))
        assert len(original_seq) == len(source_seq)

        original_deocer_target = self.padding_seq(original_seq)



        if self.train:
            sample = {
                'input': torch.LongTensor(original_deocer_target),
                'target': torch.LongTensor(original_deocer_target),
                'performance': torch.FloatTensor(original_p),  # the performance
                'opt_length': self.padded_length_op_list[item]
            }
        else:
            sample = {
                'input': torch.LongTensor(original_deocer_target),
                'target': torch.LongTensor(original_deocer_target),
                'performance': torch.FloatTensor(original_p),  # the performance
                'opt_length': self.padded_length_op_list[item]
            }
        return sample

    def __len__(self):
        return len(self.operation_list)

    def padding_seq(self, seq):
        seq = [int(item) for item in seq]
        t_padding = [int(self.vocab_size) for _ in range(self.max_seq_length - len(seq))]
        seq.extend(t_padding)
        return seq