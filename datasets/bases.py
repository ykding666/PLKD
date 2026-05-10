from PIL import Image, ImageFile

from torch.utils.data import Dataset
import os.path as osp
import random
import torch
ImageFile.LOAD_TRUNCATED_IMAGES = True


def read_image(img_path):
    """Keep reading image until succeed.
    This can avoid IOError incurred by heavy IO process."""
    got_img = False
    if not osp.exists(img_path):
        raise IOError("{} does not exist".format(img_path))
    while not got_img:
        try:
            img = Image.open(img_path).convert('RGB')
            got_img = True
        except IOError:
            print("IOError incurred when reading '{}'. Will redo. Don't worry. Just chill.".format(img_path))
            pass
    return img


class BaseDataset(object):
    """
    Base class of reid dataset
    """

    def get_imagedata_info(self, data):
        pids, cams, tracks = [], [], []
        for _, pid, camid, trackid,_ in data:
            pids += [pid]
            cams += [camid]
            tracks += [trackid]
        pids = set(pids)
        cams = set(cams)
        tracks = set(tracks)
        num_pids = len(pids)
        num_cams = len(cams)
        num_imgs = len(data)
        num_views = len(tracks)
        return num_pids, num_imgs, num_cams, num_views

    def print_dataset_statistics(self):
        raise NotImplementedError


class BaseImageDataset(BaseDataset):
    """
    Base class of image reid dataset
    """

    def print_dataset_statistics(self, train, query, gallery):
        num_train_pids, num_train_imgs, num_train_cams, num_train_views = self.get_imagedata_info(train)
        num_query_pids, num_query_imgs, num_query_cams, num_train_views = self.get_imagedata_info(query)
        num_gallery_pids, num_gallery_imgs, num_gallery_cams, num_train_views = self.get_imagedata_info(gallery)

        print("Dataset statistics:")
        print("  ----------------------------------------")
        print("  subset   | # ids | # images | # cameras")
        print("  ----------------------------------------")
        print("  train    | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_train_cams))
        print("  query    | {:5d} | {:8d} | {:9d}".format(num_query_pids, num_query_imgs, num_query_cams))
        print("  gallery  | {:5d} | {:8d} | {:9d}".format(num_gallery_pids, num_gallery_imgs, num_gallery_cams))
        print("  ----------------------------------------")

from datasets.mask import read_person_mask
from torchvision import transforms as T

class SegmentationTransforms:
    @staticmethod
    def train_transform(size=(256, 128)):
        return T.Compose([
            T.Resize(size, interpolation=3),
            # T.RandomHorizontalFlip(0.5),
            # T.Pad(10),
            # T.RandomCrop(size),
        ])

    @staticmethod
    def test_transform(size=(256, 128)):
        return T.Compose([
            T.Resize(size, interpolation=3),
        ])

class ImageDataset(Dataset):
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

        ##################
        self.seg_train = SegmentationTransforms.train_transform()
        self.seg_test = SegmentationTransforms.test_transform()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, pid, camid, trackid, seg_path = self.dataset[index]
        img = read_image(img_path)

        if self.transform is not None:
            img = self.transform(img)


        #############
        sem = torch.tensor(read_person_mask(seg_path))  # S H W
        # img_sem = torch.cat([img, sem], dim=0)

        if 'train' in seg_path:
            img_seg = self.seg_train(sem)
        elif 'test' in seg_path:
            img_seg = self.seg_test(sem)
        elif 'query' in seg_path:
            img_seg = self.seg_test(sem)
        elif 'gallery' in seg_path:
            img_seg = self.seg_test(sem)



        return img, pid, camid, trackid, img_path.split('/')[-1],img_seg