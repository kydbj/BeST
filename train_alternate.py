import os
import torch
from vitberthash_model import load_model
import torch.optim as optim
import eval as Eval
import time
import torch.nn as nn
import torch.nn.functional as F
import torch

torch.multiprocessing.set_sharing_strategy('file_system')


class Video2VideoTripletLoss(nn.Module):
    def __init__(self, margin=1.0, device=None):
        super(Video2VideoTripletLoss, self).__init__()
        self.margin = margin
        self.device = device
    def forward(self, anchor_video, positive_video, negative_video):
        # 计算图像和文本之间的距离
        txt2img_distance = F.pairwise_distance(anchor_video, positive_video) - F.pairwise_distance(anchor_video, negative_video) + self.margin
        # 取距离的最大值作为损失值
        # distance = torch.max(img_distance, txt_distance)
        # 原来没有这个，并行后加的
        #loss = torch.mean(torch.max(txt2img_distance, torch.tensor(0).to(self.device)))
        t = torch.tensor(0)
        t = t.to(self.device)
        loss = torch.mean(torch.max(txt2img_distance, t))

        return loss


def train_model(
        train_loader=None
        , q_image_loader=None
        , r_image_loader=None
        , bert_config='./BertConfig'
        , vit_config = './VitConfig'
        , hashembeding_dim=64
        , device='cuda:6'
        , margin=1.0
        , max_iter=100
        , lr=1e-4
        , fileindex='0'
        , result_log_dir = None
        , result_weight_dir = None
        , block1_batch_num = 0
        , turn_period=1
):
    with open(os.path.join(result_log_dir, fileindex + '.txt'), mode='a+', encoding='utf-8') as f:
        f.write('margin = {}\n'.format(margin))
        f.write('hashembeding_dim = {}\n'.format(hashembeding_dim))
        f.write('lr = {}\n'.format(lr))
        f.close()

    # Device
    use_device = torch.device(device)

    # Load model, 使用 图文检索中 训练好的特征提取参数  #
    model = load_model(device=device, vit_config=vit_config, bert_config=bert_config, hashcode_size=hashembeding_dim)
    # weights_path = './weight/fcvid1/32_96.pth'
    # state_dict = torch.load(weights_path,map_location=device)
    # # state_dict = torch.load(weights_path)

    criterion = Video2VideoTripletLoss(margin=margin, device=device)
    optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-3)

    finetune = [
                'model.visual.proj',
                'model.visual.ln_post.weight',
                'model.visual.ln_post.bias',
                "model.visual.transformer.resblocks.23.attn.in_proj_weight",
                "model.visual.transformer.resblocks.23.attn.in_proj_bias",
                "model.visual.transformer.resblocks.23.attn.out_proj.weight",
                "model.visual.transformer.resblocks.23.attn.out_proj.bias",
                "model.visual.transformer.resblocks.23.ln_1.weight",
                "model.visual.transformer.resblocks.23.ln_1.bias",
                "model.visual.transformer.resblocks.23.mlp.c_fc.weight",
                "model.visual.transformer.resblocks.23.mlp.c_fc.bias",
                "model.visual.transformer.resblocks.23.mlp.c_proj.weight",
                "model.visual.transformer.resblocks.23.mlp.c_proj.bias",
                "model.visual.transformer.resblocks.23.ln_2.weight",
                "model.visual.transformer.resblocks.23.ln_2.bias"
                ]
    for name, param in model.Vit.named_parameters():
        if name in finetune:
            print(name)
            param.requires_grad = True
        else:
            param.requires_grad = False

    # for name, param in model.BertHash.named_parameters():
    #     param.requires_grad = False

    train_order = ['vit', 'bert']
    turn_period = turn_period  # 每6个epoch交换一次，vit每次50个batch
    turn = 0 # 0 vit 1 bert，初始化成0 先bert


    best_acc = 0.
    since_time = time.time()

    for epoch in range(0, max_iter, ):
        # Logger
        print('Epoch {}/{}'.format(epoch + 1, max_iter))
        print('-' * 20)
        with open(os.path.join(result_log_dir, fileindex + '.txt'), mode='a+', encoding='utf-8') as f:
            f.write('Epoch {}/{}\n'.format(epoch + 1, max_iter))
            f.write('-' * 20)
            f.write('\n')
            f.close()

        # # 确定当前要训练的模块
        if epoch % turn_period == 0:
            # if turn == 0:  # 需要更换优化的block，并且上一个训练的是block1，保存block1的训练特征
            #     ####1、
            #     print('保存block1的特征')
            #     save_train(model.Vit, use_device, epoch, processor)
            # if epoch != 5:
            turn = turn ^ 1

        # 对相应的模块设置可训练和不可训练
        if turn == 0: # vit 训练
            for name, param in model.Vit.named_parameters():
                if name in finetune:
                    param.requires_grad = True
            for name, param in model.BertHash.named_parameters():
                param.requires_grad = False

            print(train_order[turn] + ' start to optimization')


        elif turn == 1:
            for name, param in model.Vit.named_parameters():
                param.requires_grad = False
            for name, param in model.BertHash.named_parameters():
                param.requires_grad = True

            print(train_order[turn] + ' start to optimization')

        train(model, train_loader, criterion, optimizer, use_device
              , result_log_dir, fileindex)
        best_acc = test(model, q_image_loader, r_image_loader, hashembeding_dim,
                        use_device, result_log_dir, fileindex, result_weight_dir, best_acc)


    time_elapsed = time.time() - since_time
    print('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    print('Best average ACC: {:4f}'.format(best_acc))



def train(model, train_loader, criterion, optimizer, use_device, result_log_dir, fileindex):

    model.train()
    t_loss = 0.
    time_start = time.time()

    for index, data in enumerate(train_loader):
        print(f'{index}')
        # if index % 50 == 0:
        #     print(f'{index}')

        anchor_video, positive_video, negative_video, aw, pw, nw, anchor_mask, positive_mask, negative_mask = data  # tensor(cpu)

        anchor_video = [anchor.to(use_device) for anchor in anchor_video]
        anchor_mask = anchor_mask.to(use_device)
        aw = aw.to(use_device)
        # aw = None

        positive_video = [positive.to(use_device) for positive in positive_video]
        positive_mask = positive_mask.to(use_device)
        pw = pw.to(use_device)
        # pw = None

        negative_video = [negative.to(use_device) for negative in negative_video]
        negative_mask = negative_mask.to(use_device)
        nw = nw.to(use_device)

        # nw = None
        optimizer.zero_grad()
        ai = model(anchor_video, anchor_mask, aw)
        pi = model(positive_video, positive_mask, pw)
        ni = model(negative_video, negative_mask, nw)

        loss = criterion(ai, pi, ni)
        loss.backward()
        optimizer.step()
        t_loss += loss.item()

    epoch_loss = t_loss / (len(train_loader.dataset) / 128)

    print('Train Loss: {:.6f}'.format(epoch_loss))
    param_name_string = "BertHash.bert.encoder.layer.{}.attention.self.scalar_parameter"
    param_names = [param_name_string.format(i) for i in range(2)]
    param_value = []
    for param_name in param_names:
        if param_name in model.state_dict():
            param_value.append(model.state_dict()[param_name])
    print(*param_value, sep=' ')

    time_end = time.time() - time_start
    print('Epoch training in {:.0f}m {:.0f}s'.format(time_end // 60, time_end % 60))
    with open(os.path.join(result_log_dir, fileindex + '.txt'), mode='a+', encoding='utf-8') as f:
        f.write('Train Loss: {:.6f}\n'.format(epoch_loss))
        f.write('Scalar:' + ' '.join(map(str, param_value)) + '\n')
        f.close()

def test(model, q_image_loader, r_image_loader, hashembeding_dim, use_device
         ,result_log_dir, fileindex, result_weight_dir, best_acc):

    model.eval()
    time_start = time.time()

    with torch.no_grad():
        q_image_code, q_image_targets = generate_code(model, q_image_loader, hashembeding_dim, use_device)
        r_image_code, r_image_targets = generate_code(model, r_image_loader, hashembeding_dim, use_device)

    mAP = Eval.mean_average_precision(
        q_image_code.to(use_device),
        r_image_code.to(use_device),
        q_image_targets.to(use_device),
        r_image_targets.to(use_device),
        use_device
    )

    result = 'mAP: {:.4f}'.format(mAP)
    print(result)
    time_end = time.time() - time_start
    print('Epoch training in {:.0f}m {:.0f}s'.format(time_end // 60, time_end % 60))

    with open(os.path.join(result_log_dir, fileindex + '.txt'), mode='a+', encoding='utf-8') as f:
        f.write(result + '\n')
        f.close()

    if mAP > best_acc:
        model_state_dict = model.state_dict()
        dir = os.path.join(result_weight_dir, fileindex + '_' + str(hashembeding_dim) + '.pth')
        state = {
            'berthash': model_state_dict,
        }
        torch.save(state, dir)
        print('saved')

    return  mAP if mAP > best_acc else best_acc


def generate_code(model, dataloader, code_length, device):
    """
    Generate hash code
    Args
        dataloader(torch.utils.data.dataloader.DataLoader): Data loader.
        code_length(int): Hash code length.
        device(torch.device): Using gpu or cpu.
    Returns
        code(torch.Tensor): Hash code.
    """
    model.eval()
    with torch.no_grad():
        N = len(dataloader.dataset)
        numclass = dataloader.dataset.num_classes
        code = torch.zeros([N, code_length])
        target = torch.zeros([N, numclass])
        for data, data_weight, data_mask, tar, index in dataloader:
            # for data, data_mask, tar, index in dataloader:
            print(index)
            data = [anchor.to(device) for anchor in data]
            data_mask = data_mask.to(device)
            data_weight = data_weight.to(device)
            hash_code = model(data, data_mask, data_weight)
            code[index, :] = hash_code.sign().cpu()
            target[index, :] = tar.clone().cpu()
    torch.cuda.empty_cache()
    return code, target


if __name__ == '__main__':
    bertconfig = '/home/sunzhe/dvit2/vit_bert_2layer/BertConfig'
    vitconfig = '/home/sunzhe/dvit2/vit_bert_2layer/VitConfig'
    model = load_model(device='cuda:0', vit_config=vitconfig, bert_config=bertconfig, hashcode_size=64)
    from dataset_per_label_find import load_data,QRDataset  # 修改

    train_dataloader, val_dataloader, data_dataloader = load_data(
        data_set_config = 'Anet.json'   # 修改， Anet_z 中的所有权重都大于1
        ,batch_size = 2
        ,num_workers = 10                # 修改
    )

    a,b = generate_code(model,val_dataloader,64,'cuda:0')
