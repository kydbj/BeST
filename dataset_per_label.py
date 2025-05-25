import random
import json
import h5py
import torch
from torch.utils.data import Dataset
from torch.utils.data.dataloader import DataLoader
import json
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from PIL import Image
import os
# 每个视频只考虑一个标签，anet可以使用，因为它的有多个不同标签的数量很少，而fcvid有多个不同的标签的数量很多，所以每个都有不同的加速方法
torch.multiprocessing.set_sharing_strategy('file_system')


def _convert_to_rgb(image):
    return image.convert('RGB')

class ImgPreprocessor():
    def __init__(self,model_dir):
        super().__init__()
        self.image_resolution = json.load(
            open(
                '{}/vision_model_config.json'.format(model_dir),
                encoding='utf-8'))['image_resolution']
        self.img_preprocess = self._build_image_transform()

    def _build_image_transform(self):

        transform = Compose([
            Resize((self.image_resolution, self.image_resolution),
                   interpolation=Image.BICUBIC),
            _convert_to_rgb,
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073),
                      (0.26862954, 0.26130258, 0.27577711)),
        ])

        return transform

    def __call__(self, input):

        image_tensor = torch.stack(
            [self.img_preprocess(elem)
             for elem in input],  # noqa
            dim=0)  # noqa

        return image_tensor

class TrainDataset(Dataset):  #  video_name, frame_count, class_label = line.strip().split(',')[0:3]  这一行要修改一下

    def __init__(self, config_file, imageInfo, weights, processor):
        with open(config_file, 'r') as f:
            config = json.load(f)
            f.close()
        self.dataset = config['dataset']

        self.imageInfo = imageInfo
        self.weights = weights # 从h5文件中读取出来的特征,key-value形式

        self.processor = processor

        self.list_file = config['train_list']
        self.video_data = self.load_videos_from_file(self.list_file) # video_data[1] = [a,b,c,d,...]: 属于第一类的视频名字有a,b,c,d...
        self.classes = list(self.video_data.keys()) # [1,2,3,4..]
        self.indexes = self._make_indexes(self.video_data) #  indexes: [(0,1),(1,1),(2,1),(3,1),...(0,2),(1,2),(2,2),(3,2)]


    # video_data[1] = [a,b,c,d,...] : 属于第一类的视频名字有a,b,c,d...
    # video_data[2] = [e,f,g,h,...] : 属于第一类的视频名字有e,f,g,h,...
    def load_videos_from_file(self,file_path):
        video_data = {}
        if self.dataset == 'actnet':
            with open(file_path, 'r') as file:
                for line in file:
                    video_name, frame_count, class_label = line.strip().split(',')[0:3]
                    class_label = int(class_label)  # Convert class label to integer

                    if class_label not in video_data:
                        video_data[class_label] = []

                    video_data[class_label].append(video_name)
        elif self.dataset == 'fcvid':
            with open(file_path, 'r') as file:
                for line in file:
                    video_name, class_label = line.strip().split(',')[0:2]
                    class_label = int(class_label)  # Convert class label to integer

                    if class_label not in video_data:
                        video_data[class_label] = []

                    # Append the video information to the class list
                    video_data[class_label].append(video_name)

        return video_data

    #   video_data[1] = [a,b,c,d,...]； video_data[2] = [a,b,c,d,...]；
    #   indexes: [(0,1),(1,1),(2,1),(3,1),...(0,2),(1,2),(2,2),(3,2)]
    def _make_indexes(self, video_data):
        """
        Create a list of indexes for all videos, maintaining class information.
        :param video_data: A dictionary with class labels and their corresponding videos.
        :return: A list of tuples, each containing the video index and its class label.
        """
        indexes = []
        for class_label, videos in video_data.items():
            for i in range(len(videos)):
                indexes.append((i, class_label))
        return indexes


    # index： indexes: [(0,1),(1,1),(2,1),(3,1),...(0,2),(1,2),(2,2),(3,2)]中的下标，整体下标
    # class_index : index对应视频在该类的序号
    def __getitem__(self, index):

        class_index, class_label = self.indexes[index]
        anchor = self.video_data[class_label][class_index] # name

        pos_class_index = (class_index + random.randint(1, len(self.video_data[class_label]) - 1)) % len(
                self.video_data[class_label])
        pos = self.video_data[class_label][pos_class_index]


        neg_classes = [cls for cls in self.classes if cls != class_label]
        neg_class_label = random.choice(neg_classes)
        neg_class_index = random.choice(range(len(self.video_data[neg_class_label])))
        neg = self.video_data[neg_class_label][neg_class_index]


        anchorInfo = self.imageInfo[anchor]
        posInfo = self.imageInfo[pos]
        negInfo = self.imageInfo[neg]


        # 返回特征

        anchor_images_files = [os.path.join(anchorInfo['path'], anchor, i) for i in anchorInfo['images']]
        pos_images_files = [os.path.join(posInfo['path'], pos, i) for i in posInfo['images']]
        neg_images_files = [os.path.join(negInfo['path'], neg, i) for i in negInfo['images']]


        ai = [Image.open(i).convert('RGB') for i in anchor_images_files]
        pi = [Image.open(i).convert('RGB') for i in pos_images_files]
        ni = [Image.open(i).convert('RGB') for i in neg_images_files]

        f1 = self.processor(ai)
        f2 = self.processor(pi)
        f3 = self.processor(ni)

        w1 = self.weights[anchor].float()
        w2 = self.weights[pos].float()
        w3 = self.weights[neg].float()

        return f1, f2, f3, w1, w2, w3

    def __len__(self):
        """
        Get the total number of videos.
        :return: Number of videos.
        """
        return len(self.indexes)


class TrainDatasetForAnet_PairwiseLoss(Dataset):  #  video_name, frame_count, class_label = line.strip().split(',')[0:3]  这一行要修改一下

    def __init__(self, config_file, features):
        with open(config_file, 'r') as f:
            config = json.load(f)
            f.close()
        self.dataset = config['dataset']
        self.features = features # VGG 特征
        self.list_file = config['train_list'] # 保存要训练的数据的名称
        self.video_data = self.load_videos_from_file(self.list_file) # 名称加载成字典
        self.classes = config['num_class']
        self.indexes = self._make_indexes(self.video_data) # (类别中的次序，类别)

    # 将.txt文件加载成字典
    def load_videos_from_file(self,file_path):
        video_data = {}
        if self.dataset == 'Anet':
            with open(file_path, 'r') as file:
                for line in file:
                    video_name, frame_count, class_label = line.strip().split(',')[0:3]
                    class_label = int(class_label)  # Convert class label to integer

                    if class_label not in video_data:
                        video_data[class_label] = []

                    # Append the video information to the class list
                    video_data[class_label].append(video_name)
        elif self.dataset == 'FCVID':
            with open(file_path, 'r') as file:
                for line in file:
                    video_name, class_label = line.strip().split(',')[0:2]
                    class_label = int(class_label)  # Convert class label to integer

                    if class_label not in video_data:
                        video_data[class_label] = []

                    # Append the video information to the class list
                    video_data[class_label].append(video_name)

        return video_data


    def _make_indexes(self, video_data):
        """
        Create a list of indexes for all videos, maintaining class information.
        :param video_data: A dictionary with class labels and their corresponding videos.
        :return: A list of tuples, each containing the video index and its class label.
        """
        indexes = []
        for class_label, videos in video_data.items():
            for i in range(len(videos)):
                indexes.append((i, class_label))
        print('video number:%d' % (len(indexes)))
        return indexes

    def __getitem__(self, index):

        video_index, class_label = self.indexes[index]
        video = self.video_data[class_label][video_index]
        feature = self.features[video]

        if self.dataset == 'Anet':
            target_onehot = torch.nn.functional.one_hot(torch.tensor(class_label), num_classes=self.classes).float() # 标签独热码，这个标签默认是Long类型的
        elif self.dataset == 'FCVID':
            target_onehot = torch.nn.functional.one_hot(torch.tensor(class_label-1), num_classes=self.classes).float() # 标签独热码

        return feature, target_onehot


    def __len__(self):
        """
        Get the total number of videos.
        :return: Number of videos.
        """
        return len(self.indexes)


class QRDataset(Dataset):
    def __init__(self, config_file, imageInfo, weights, processor, phase='retrieval'): # val, test, dataset
        with open(config_file, 'r') as f:
            config = json.load(f)


        self.dataset = config['dataset']
        # 数据名称
        if phase == 'val':
            self.list_file = config['val_list']
        elif phase == 'test':
            self.list_file = config['test_list']
        elif phase == 'retrieval':
            self.list_file = config['retrieval_list']

        self.processor = processor
        self.num_classes = config['num_class']
        self.imageInfo = imageInfo
        self.weights = weights
        self.video_data = self.load_videos_from_file(self.list_file) # 名称加载成字典
        self.indexes = self._make_indexes(self.video_data) # (类别，名称)


    # 将.txt文件加载成字典
    def load_videos_from_file(self,file_path):
        video_data = {}
        if self.dataset == 'actnet':
            with open(file_path, 'r') as file:
                for line in file:
                    video_name, frame_count, class_label = line.strip().split(',')[0:3]
                    class_label = int(class_label)  # Convert class label to integer

                    if class_label not in video_data:
                        video_data[class_label] = []

                    # Append the video information to the class list
                    video_data[class_label].append(video_name)
        elif self.dataset == 'fcvid':
            with open(file_path, 'r') as file:
                for line in file:
                    video_name, class_label = line.strip().split(',')[0:2]
                    class_label = int(class_label)  # Convert class label to integer

                    if class_label not in video_data:
                        video_data[class_label] = []

                    # Append the video information to the class list
                    video_data[class_label].append(video_name)

        return video_data

    def _make_indexes(self, video_data):
        """
        Create a list of indexes for all videos, maintaining class information.
        :param video_data: A dictionary with class labels and their corresponding videos.
        :return: A list of tuples, each containing the video index and its class label.
        """
        indexes = []
        for class_label, videos in video_data.items():
            for i in range(len(videos)):
                indexes.append((i, class_label))
        print('video number:%d' % (len(indexes)))
        return indexes


    def __getitem__(self, index):
        video_index, class_label = self.indexes[index] #
        video = self.video_data[class_label][video_index]

        anchorInfo = self.imageInfo[video]
        anchor_images_files = [os.path.join(anchorInfo['path'], video, i) for i in anchorInfo['images']]
        ai = [Image.open(i).convert('RGB') for i in anchor_images_files]
        f1 = self.processor(ai)
        aw = self.weights[video].float() # 找到权重


        if self.dataset == 'actnet':
            target_onehot = torch.nn.functional.one_hot(torch.tensor(class_label), num_classes=self.num_classes).float() # 标签独热码
        elif self.dataset == 'fcvid':
            target_onehot = torch.nn.functional.one_hot(torch.tensor(class_label-1), num_classes=self.num_classes).float() # 标签独热码

        return f1, aw, target_onehot, index

    def __len__(self):
        return len(self.indexes)



def load_test_data(data_set_config,batch_size,num_workers):


    with open(data_set_config, 'r') as f:
        config = json.load(f)
        f.close()
    with open(config['image_path'], 'r') as f:
        imageInfo = json.load(f)
        f.close()
    processor = ImgPreprocessor('/home/sunzhe/dvit2/vit_bert_2layer_new/VitConfig')

    query_dataloader = DataLoader(
        QRDataset(config_file=data_set_config,
                  imageInfo=imageInfo,
                  phase='test',
                  processor=processor,
                  ),
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=False,
    )

    retrival_dataloader = DataLoader(
        QRDataset(config_file=data_set_config,
                  imageInfo=imageInfo,
                  phase='retrieval',
                  processor=processor,
                  ),
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=False,

    )

    return  query_dataloader, retrival_dataloader


def load_h5_file_to_memory(file_path):
    weight = {}
    with h5py.File(file_path, 'r') as h5_file:
        # Iterate over keys in the h5 file and load the datasets into memory
        for key in h5_file.keys():
            weight[key] = torch.tensor(h5_file[key]['weights'][...])
    return weight

def load_data(data_set_config,batch_size,num_workers):


    def collate_fn_queue(batch):

        max_len_aif = 25

        # Create placeholders for padded sequences and masks
        aif_list = []
        padded_aw = []
        masks_aif = []
        target = []
        indexs = []

        for item in batch:
            # Get sequences
            aif, aw, target_onehot, index = item

            # Get lengths of sequences
            len_aif = len(aif)

            # Create padded sequences and masks
            aif_list.append(aif)
            padded_aw.append(torch.cat([aw, torch.zeros(max_len_aif - len_aif, dtype=aif.dtype)], dim=0))
            masks_aif.append(torch.cat([torch.ones(len_aif), torch.zeros(max_len_aif - len_aif)], dim=0))
            target.append(target_onehot)
            indexs.append(index)

            # Stack all the padded sequences and masks
        padded_aw = torch.stack(padded_aw)
        masks_aif = torch.stack(masks_aif)
        target = torch.stack(target)

        # Return padded sequences and masks
        return aif_list, padded_aw, masks_aif, target, indexs

    def collate_fn(batch):
        # 在这里准备好其他的，先不准备填充特征
        max_len_aif = 25
        max_len_pif = 25
        max_len_nif = 25

        aif_list = []
        pif_list = []
        nif_list = []

        padded_aw = []
        padded_pw = []
        padded_nw = []

        masks_aif = []
        masks_pif = []
        masks_nif = []

        for item in batch:
            aif, pif, nif, aw, pw, nw = item

            # 长度
            len_aif = len(aif)
            len_pif = len(pif)
            len_nif = len(nif)
            # aif_lens.append(len_aif)
            # pif_lens.append(len_pif)
            # nif_lens.append(len_nif)

            # 特征
            aif_list.append(aif)
            pif_list.append(pif)
            nif_list.append(nif)

            # mask
            masks_aif.append(torch.cat([torch.ones(len_aif), torch.zeros(max_len_aif - len_aif)], dim=0))
            masks_pif.append(torch.cat([torch.ones(len_pif), torch.zeros(max_len_pif - len_pif)], dim=0))
            masks_nif.append(torch.cat([torch.ones(len_nif), torch.zeros(max_len_nif - len_nif)], dim=0))

            # weight
            padded_aw.append(torch.cat([aw, torch.zeros(max_len_aif - len_aif, dtype=aif.dtype)], dim=0))
            padded_pw.append(torch.cat([pw, torch.zeros(max_len_pif - len_pif, dtype=pif.dtype)], dim=0))
            padded_nw.append(torch.cat([nw, torch.zeros(max_len_nif - len_nif, dtype=nif.dtype)], dim=0))

        # 特征
        # aif_list = torch.cat(aif_list)
        # pif_list = torch.cat(pif_list)
        # nif_list = torch.cat(nif_list)

        padded_aw = torch.stack(padded_aw)
        padded_pw = torch.stack(padded_pw)
        padded_nw = torch.stack(padded_nw)

        masks_aif = torch.stack(masks_aif)
        masks_pif = torch.stack(masks_pif)
        masks_nif = torch.stack(masks_nif)

        return aif_list, pif_list, nif_list, padded_aw, padded_pw, padded_nw, \
               masks_aif, masks_pif, masks_nif
            #, aif_lens,pif_lens,nif_lens

    with open(data_set_config, 'r') as f:
        config = json.load(f)
        f.close()
    weights = load_h5_file_to_memory(config['weight_path'])

    with open(config['image_path'], 'r') as f:
        imageInfo = json.load(f)
        f.close()
    processor = ImgPreprocessor('/home/sunzhe/dvit2/vit_bert_2layer_new/VitConfig')

    train_dataloader = DataLoader(
        TrainDataset(config_file=data_set_config,   # 输出 特征和对应标签
                    imageInfo=imageInfo,
                     processor = processor,
                     weights=weights,
                     ),
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=False,
        collate_fn=collate_fn

    )

    query_dataloader = DataLoader(
        QRDataset(config_file=data_set_config,
                  imageInfo=imageInfo,
                  processor = processor,
                  phase='val',
                  weights=weights,
                  ),
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=False,
        collate_fn=collate_fn_queue

    )

    retrival_dataloader = DataLoader(
        QRDataset(config_file=data_set_config,
                  imageInfo=imageInfo,
                  processor = processor,
                  phase='retrieval',
                  weights=weights,
                  ),
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=False,
        collate_fn=collate_fn_queue

    )
    return train_dataloader, query_dataloader, retrival_dataloader

if __name__ == '__main__':

    # data_set_config = './Anet.json'
    # batch_size = 2
    # num_workers = 10
    # a,b,c = load_data(data_set_config, batch_size, num_workers)
    # z = next(iter(a))
    # print(z)


    # class TrainDataset(Dataset):  # video_name, frame_count, class_label = line.strip().split(',')[0:3]  这一行要修改一下
    #
    #     def __init__(self,data,weight):
    #         self.data = data
    #         self.weight = weight
    #
    #
    #     def __getitem__(self, index):
    #
    #         return self.data[index],self.data[index+1],self.data[index+2],\
    #                self.weight[index],self.weight[index+1],self.weight[index+2]
    #
    #     def __len__(self):
    #         """
    #         Get the total number of videos.
    #         :return: Number of videos.
    #         """
    #         return len(self.data)

    # data = []
    # weight = []
    #  for i in range(100):
    #     n = random.randint(2,8)
    #     print(n)
    #     data.append(torch.randn(n,500))
    #     weight.append(torch.randn(n))
    #
    # dataset = TrainDataset(data,weight)
    #
    # dataloader = DataLoader(
    #     dataset = dataset,
    #     batch_size=4,
    #     shuffle=True,
    #     collate_fn=collate_fn
    # )
    # aif_list, pif_list, nif_list, padded_aw, padded_pw, padded_nw, \
    # masks_aif, masks_pif, masks_nif = next(iter(dataloader))
    # print(aif_list)
    # print(padded_aw)
    # print(masks_aif)

    #
    # class TestDataset(Dataset):  # video_name, frame_count, class_label = line.strip().split(',')[0:3]  这一行要修改一下
    #
    #     def __init__(self,data,weight,label,classes):
    #         self.data = data
    #         self.weight = weight
    #         self.label = label
    #         self.numclass = classes
    #
    #
    #     def __getitem__(self, index):
    #
    #         target_onehot = torch.nn.functional.one_hot(torch.tensor(self.label[index]),
    #                                                     num_classes=self.numclass).float() # 标签独热码
    #
    #
    #         return self.data[index], self.weight[index], target_onehot, index
    #
    #     def __len__(self):
    #         """
    #         Get the total number of videos.
    #         :return: Number of videos.
    #         """
    #         return len(self.data)

    # data = []
    # weight = []
    # label = []
    # for i in range(100):
    #     n = random.randint(2,8)
    #     print(n)
    #     data.append(torch.randn(n,500))
    #     weight.append(torch.randn(n))
    #     label.append(n)
    # 
    # dataset = TestDataset(data,weight,label,classes=10)
    # 
    # dataloader = DataLoader(
    #     dataset = dataset,
    #     batch_size=4,
    #     shuffle=False,
    #     collate_fn=collate_fn_queue
    # )
    # aif_list, padded_aw, masks_aif, target, indexs = next(iter(dataloader))
    # print(aif_list)
    # print(padded_aw)
    # print(masks_aif)
    # print(target)
    # print(indexs)

    data_set_config = './Anet.json' # 参数 2
    train_dataloader, val_dataloader, data_dataloader = load_data(
        data_set_config = data_set_config   # 修改， Anet_z 中的所有权重都大于1
        ,batch_size = 128
        ,num_workers = 10                # 修改
    )

    anchor_video, positive_video, negative_video, aw, pw, nw, \
    anchor_mask, positive_mask, negative_mask = next(iter(train_dataloader))
    print(anchor_video)
    print(aw)
    print(anchor_mask.shape)

    # data = DataLoader(
    #     TrainDataset('./dataset/actnet/Anet.json', features),
    #     batch_size=5,
    #     num_workers=0,
    #     shuffle=True,
    #     pin_memory=False,
    # )

    # query_dataloader = DataLoader(
    #     QRDataset(config_file='./BertConfig/Anet.json',
    #               features=features,
    #               phase='val',
    #              ),
    #         batch_size=10,
    #         num_workers=0,
    #         shuffle=False,
    #         pin_memory=False,
    # )

    # a,b = next(iter(data))
    # print(a)
    # print(b)
    # print(c)


