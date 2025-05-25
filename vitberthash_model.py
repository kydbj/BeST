'''
# 使注意力矩阵缩放因子能够被训练
'''
import os
import sys
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers2 import BertPreTrainedModel
from transformers_z5s import BertModel, BertConfig  # 更改 scalar，并且每个scalar不一样
import torch
from torch import nn
from modelscope.models.multi_modal.clip.model import CLIP_vit # 这是创建clip模型的包，里面有Bert和Vit的模型定义
import json
# 关键帧

def load_model(device='cuda:6', vit_config='./VitConfig', bert_config='./BertConfig', hashcode_size=256):

    cls = torch.load('../cls.pt')

    ViT = ViTModel(vit_config)
    BertHash = BertHashModel(model_config_path = bert_config, hashcode_size = hashcode_size)

    model = VitBertHashModel(ViT, BertHash, cls)

    model.to(device)

    return model


def pad_and_stack_tensors(tensor_list):
    # 目标尺寸
    target_size = (25, 768)

    # 填充每个张量
    padded_tensors = [torch.nn.functional.pad(tensor, (0, 0, 0, target_size[0] - tensor.size(0))) for tensor in tensor_list]

    # 堆叠张量
    stacked_tensor = torch.stack(padded_tensors)

    return stacked_tensor

class VitBertHashModel(nn.Module):

    def __init__(self, Vit=None, BertHash=None, cls=None):
        super(VitBertHashModel, self).__init__()
        # 这两行在不同情况下，交替注释就行
        # self.cls = torch.nn.Parameter(cls.float(), requires_grad=True) # 原本没有这行
        self.cls = cls.float() #原本是这样的
        self.Vit = Vit
        self.BertHash = BertHash

    def forward(self, x, mask = None, weights=None):
        # if self.Vit:
        #     x = self.Vit(x)                     # (batch ， 25 ， 768)

        # x 是一个列表
        ViT_res = [self.Vit(vit_input).squeeze(1) for vit_input in x]

        # 然后将ViT_res进行补全，把[(3,768),(5,768),(10,768),(20,768),...] 统一成(25,768),并且stack成(n,25,768)
        x = pad_and_stack_tensors(ViT_res)

        ## 中间要加上一个 预训练 cls
        '''
        加上一个cls的处理：预训练，随机初始化
        已经加上了
        '''
        batch = x.shape[0]
        cls = self.cls.to(x.device)
        expanded_cls = cls.expand(batch, -1)
        in_berthash = torch.cat((expanded_cls.unsqueeze(1), x), dim=1)   # (batch ， 26 ， 768)

        expanded_mask = torch.ones(batch)
        expanded_mask = expanded_mask.to(mask.device)
        in_berthash_mask = torch.cat((expanded_mask.unsqueeze(1), mask), dim=-1)  # 给cls增加一个mask， (batch ， 25) -> (batch ， 26)

        if not (weights == None):
            expanded_mask = expanded_mask.to(weights.device)
            weights = torch.cat((expanded_mask.unsqueeze(1), weights), dim=-1)    # 给cls增加一个mask， (batch ， 25) -> (batch ， 26)


        out_hash = self.BertHash(in_berthash, in_berthash_mask, weights)

        return out_hash



class ViTModel(nn.Module):  # 这个模型默认是不训练的，根据输入的’mode‘是否是train
    def __init__(self, model_dir):
        super(ViTModel, self).__init__()

        self.json = json.load(
            open('{}/vision_model_config.json'.format(model_dir),encoding='utf-8'))

        self.embed_dim = self.json['embed_dim']
        self.image_resolution = self.json['image_resolution']
        self.vision_layers = self.json['vision_layers']
        self.vision_width = self.json['vision_width']
        self.vision_patch_size = self.json['vision_patch_size']

        self.model = CLIP_vit(
            embed_dim = self.embed_dim,
            image_resolution = self.image_resolution,
            vision_layers = self.vision_layers,
            vision_width = self.vision_width,
            vision_patch_size = self.vision_patch_size
        )

    # 输入 有可能是 （batch， 25， 3， 336， 336）
    def forward(self, x):

        batch, padding = x.shape[0], x.shape[1]
        x1 = x.view(-1, 3, self.image_resolution, self.image_resolution) # (batch， 25， 3， 336， 336) -> (batch*25， 3， 336， 336)
        y = self.model(x1).view(batch, -1, 768) # (batch*25 ， 768) -> (batch ， 25 ， 768)

        return y


class BertHashModel(nn.Module):
    """ text processed by bert model encode and get cls vector for multi classification
    """

    def __init__(self, model_config_path,hashcode_size):

        super(BertHashModel, self).__init__()

        self.model_config = BertConfig.from_pretrained(model_config_path)
        self.bert = BertModel.from_pretrained(model_config_path) # bert
        self.hashlayer = HashLayer(self.model_config.hidden_size, hashcode_size) # 哈希层

    def forward(self, x, mask, weights=None):

        out = self.bert(inputs_embeds = x, attention_mask=mask, attention_weights=weights)
        out = out.pooler_output  # cls对应的输出 ( batch, hidden_size )
        out_hash = self.hashlayer(out)  # (hidden_size, hashing_size)

        return out_hash

class HashLayer(nn.Module):

    def __init__(self, hidden_size, hashcode_size):

        super(HashLayer, self).__init__()

        self.linear1 = nn.Linear(hidden_size, hashcode_size)
        self.hashac = nn.Tanh()

    def forward(self, x):

        x = self.hashac(self.linear1(x))

        return x


if __name__ == '__main__':

    # import json
    # from torchvision.transforms import Compose, Normalize, Resize, ToTensor
    # from PIL import Image
    # import torch
    # from collections import OrderedDict
    #
    #
    #
    # weights_path = r'/home/sunzhe/dvit2/vit_bert_2layer/VitConfig/pytorch_model.bin'
    # model = load_model(device='cuda:0', vit_config='/home/sunzhe/dvit2/vit_bert_2layer/VitConfig',
    #                    bert_config='/home/sunzhe/dvit2/vit_bert_2layer/BertConfig', hashcode_size=64)
    # new_state_dict = OrderedDict()
    # # 加载大模型的预训练权重
    # big_model_weights = torch.load(weights_path)['state_dict']
    #
    # # 遍历大模型的权重并映射到小模型上
    # for big_name, big_param in big_model_weights.items():
    #     if big_name.startswith("module.visual."):
    #         new_key = big_name.replace("module.visual.", "model.visual.")
    #         if new_key in model.Vit.state_dict():
    #             new_state_dict[new_key] = big_param
    #
    # for name, param in model.Vit.named_parameters():
    #     print(name)
    # model.train()
    # model.Vit.load_state_dict(new_state_dict, strict=True)
    # ina = torch.ones((100,3,336,336)).to('cuda:0')
    # out = model.Vit.model(ina)
    # print(out)



    # weights_path = r'/home/sunzhe/dvit2/vit_bert_2layer/VitConfig/'
    # from modelscope.models import Model
    # pretrain_model = Model.from_pretrained(
    #         model_name_or_path=weights_path,
    #         device='cuda:0'
    #     )
    #
    # ina = torch.ones((2,3,336,336)).to('cuda:0')
    # ina = {'img':ina}
    # out = pretrain_model(ina)
    # print(out)
    #

    bertconfig = '/home/sunzhe/dvit2/vit_bert_2layer/BertConfig'
    vitconfig = '/home/sunzhe/dvit2/vit_bert_2layer/VitConfig'
    model = load_model(device='cuda:0', vit_config=vitconfig, bert_config=bertconfig, hashcode_size=64)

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
    # 创建一个示例张量列表
    # tensor_list = [torch.randn(3, 3,336,336).to('cuda:0'), torch.randn(5,  3,336,336).to('cuda:0'), torch.randn(10,  3,336,336).to('cuda:0'),
    #                torch.randn(6, 3,336,336).to('cuda:0')]
    # mask = torch.ones((4,25)).to('cuda:0')
    # out = model(tensor_list, mask, None)
    # print(out.shape)


    # model = load_model(device='cuda:0', vit_config='./VitConfig', bert_config='./BertConfig', hashcode_size=64)

    # from modelscope.models.multi_modal.clip.model import CLIP_vit # 这是创建clip模型的包，里面有Bert和Vit的模型定义
    # vit = CLIP_vit(
    #     embed_dim = 768,
    #     image_resolution = 336,
    #     vision_layers = 2,
    #     vision_width = 1024,
    #     vision_patch_size = 14
    # )
    # # for name, param in model.Vit.named_parameters():
    #     if param.requires_grad:
    #         print(f"Parameter: {name}, Shape: {param.size()}")


    # modelsize(vit, a, 4)
    # print(model)
    # input = torch.zeros((10,25,3,336,336)).to('cuda:0')
    # mask = torch.ones((10,25)).to('cuda:0')
    # weight = torch.randn((10,25)).to('cuda:0')
    # out = model(input,mask,weight)

    # print(out.shape)
    # def _convert_to_rgb(image):
    #     return image.convert('RGB')




    # Processor
    # class ImgPreprocessor():
    #     def __init__(self,model_dir):
    #         super().__init__()
    #         self.image_resolution = json.load(
    #             open(
    #                 '{}/vision_model_config.json'.format(model_dir),
    #                 encoding='utf-8'))['image_resolution']
    #         self.img_preprocess = self._build_image_transform()
    #
    #     def _build_image_transform(self):
    #
    #         transform = Compose([
    #             Resize((self.image_resolution, self.image_resolution),
    #                    interpolation=Image.BICUBIC),
    #             _convert_to_rgb,
    #             ToTensor(),
    #             Normalize((0.48145466, 0.4578275, 0.40821073),
    #                       (0.26862954, 0.26130258, 0.27577711)),
    #         ])
    #
    #         return transform
    #
    #     def __call__(self, input):
    #
    #         image_tensor = torch.stack(
    #             [self.img_preprocess(elem)
    #              for elem in input],  # noqa
    #             dim=0)  # noqa
    #
    #         return image_tensor




    # config
    # model_config_path = './BertConfig'
    # model_config = BertConfig.from_pretrained(model_config_path)
    # print(model_config)


    # Vit
    # from modelscope.models.multi_modal.clip.model import CLIP_vit # 这是创建clip模型的包，里面有Bert和Vit的模型定义
    # vit = CLIP_vit(
    #     embed_dim = 768,
    #     image_resolution = 336,
    #     vision_layers = 2,
    #     vision_width = 1024,
    #     vision_patch_size = 14
    # )
    # a = torch.zeros((25,1,3,336,336))  # 无法
    # b = vit(a)
    # print(b)


    # Bert
    # model_config_path = './BertConfig'
    # model = BertModel.from_pretrained(model_config_path)
    # print(model)
    # input = torch.zeros((1,25,768))
    # out = model(inputs_embeds = input)

    # Processor
    # import modelscope.preprocessors as preprocessors
    # from modelscope.utils.constant import ModeKeys
    # processorA = preprocessors.multi_modal.CLIPPreprocessor(
    #         model_dir='./VitConfig', mode=ModeKeys.INFERENCE)
    #
    # import random
    # from PIL import Image
    #
    # root = "/home/sunzhe/autoencoder/VAE/data/test"
    # images = []
    # classes = [d.name for d in os.scandir(root) if d.is_dir()]
    # for cl in classes:
    #     cur_image = os.path.join(os.path.join(root, cl), 'image')
    #     imagefiles = [os.path.join(cur_image, i) for i in os.listdir(cur_image)]
    #     images.extend(imagefiles)
    #
    # images_10 = random.sample(images, 10)
    # res1 = []
    # res2 = []
    # for image_path in images_10:
    #     # image = Image.open(image_path).convert('RGB')
    #     image = Image.open(image_path)
    #     res1.append(image)
    #     image = Image.open(image_path).convert('RGB')
    #     res2.append(image)
    # #
    # # out = processorA({'img':res})
    # # print("A",out)
    #
    # processorB = ImgPreprocessor('./VitConfig')
    # out = processorB(res1)
    # print("res1",out)
    #
    #
    # out = processorB(res2)
    # print("res2",out)
    # path = "./BertConfig"
    # #

    # model = load_model(device='cuda:3', bert_config='../BertConfig', hashcode_size=64)
    # # # 输出所有可以进行反向传播的参数
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(f"Parameter: {name}, Shape: {param.size()}")
    # #
    # print(model.BertHash.bert.encoder.layer[0].attention.self.alpha)
    # print(model.BertHash.bert.encoder.layer[1].attention.self.alpha)



    # param_name = "BertHash.bert.encoder.layer.0.attention.self.scalar_parameter"
    # if param_name in model.state_dict():
    #     param_value = model.state_dict()[param_name]
    # print(torch.exp(param_value))


    #
    # tmodel = load_model(device='cuda:2',bert_config='./BertConfig',hashcode_size=64)
    # model = tmodel.Vit
    #
    # total_params = sum(p.numel() for p in model.parameters())
    # total_params_mb = total_params * 4 / (1024 ** 2)  # 4 bytes for each float32 parameter
    # #
    # #
    # # # 计算模型参数总容量
    # print(f"Total number of parameters: {total_params_mb:.2f} MB")
    # #
    # # # 计算模型中参数个数
    # total = sum([param.nelement() for param in model.parameters()])
    # print("Number of parameter: %.2fM" % (total / 1e6))
    # #
    # # # 计算模型中可学习的参数个数
    # total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # print("Number of parameter trainable: %.2fM" % (total / 1e6))
    # weights_path = r'/home/sunzhe/dvit2/vit_bert_2layer/VitConfig/pytorch_model.bin'
    # state_dict = torch.load(weights_path)
    # keys = list(state_dict['state_dict'].keys())
    # for key in keys:
    #     if key.startswith('module.bert.'):
    #         continue
    #     print(key)
    #
    # print('\n')
    # print('\n')
    # print('\n')


