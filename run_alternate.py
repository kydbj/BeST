import argparse
import os
import random
import json
import numpy as np
import torch
from dataset_per_label_find import load_data     # 修改
from train_alternate import train_model        # 修改

torch.multiprocessing.set_sharing_strategy('file_system')


result_log_dir = './result/log/act'
result_weight_dir = '/mnt/add_disk/BeST/vit_bert_final3//act'
weight
def getfileindex():
    try:
        files = os.listdir(result_log_dir)
        fileindex = sorted([int(x.split('.')[0]) for x in files ])[-1]
    except:
        fileindex = 0

    return fileindex+1

def run():

    # 影响结果的 参数
    device = 'cuda:0' # 参数 1
    data_set_config = './Anet.json' # 参数 2
    BertConfig = '/home/sunzhe/dvit2/vit_bert_2layer/BertConfig'
    VitConfig = '/home/sunzhe/dvit2/vit_bert_2layer/VitConfig'

    turn_period = 1
    num_workers = 10 # 参数 3
    margin = 2
    max_iter = 600
    lr = 1e-4
    seed = 3346
    batch_size= 25
    hashcode_size= 64

    # Set seed
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)


    print("train device:", device)
    print("num_workers: ", num_workers)
    print("margin:",margin)
    print("lr:",lr)
    print("seed:",seed)
    print("batch_size:",batch_size)
    print("hashcode_size:",hashcode_size)
    print("data_set_config:", data_set_config)
    print("BertConfig:", BertConfig)
    print("VitConfig:", VitConfig)
    print('\n')

    # Load dataset
    train_dataloader, val_dataloader, data_dataloader = load_data(
        data_set_config = data_set_config   # 修改， Anet_z 中的所有权重都大于1
        ,batch_size = batch_size
        ,num_workers = num_workers                # 修改
    )

    # fileindex

    fileindex = str(getfileindex())
    print(fileindex)

    with open(os.path.join(result_log_dir, fileindex + '.txt'), mode='a+', encoding='utf-8') as f:
        f.write('train device: {}\n'.format(device))
        f.write('seed = {}\n'.format(seed))
        f.write('batch_size = {}\n'.format(batch_size))
        f.write('num_workers = {}\n'.format(num_workers))
        f.close()

    # Training
    train_model(
        train_loader=train_dataloader
        , q_image_loader=val_dataloader
        , r_image_loader=data_dataloader
        , hashembeding_dim=hashcode_size
        , device=device  # 修改
        , margin= margin       # 修改
        , max_iter= max_iter
        , lr= lr       # 修改
        , fileindex=fileindex
        , result_log_dir=result_log_dir
        , result_weight_dir=result_weight_dir
        , bert_config=BertConfig
        , vit_config=VitConfig
        , turn_period=turn_period
    )

if __name__ == '__main__':

    run()

