import os
import os.path as osp
import glob
from datasets.bases import BaseImageDataset


class Celeb(BaseImageDataset):
    """ Celeb-reID Dataset Class (Final Fix) """
    dataset_dir = 'Celeb-reID'

    def __init__(self, root='', verbose=True, **kwargs):
        super(Celeb, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'gallery')

        self._check_before_run()

        # 处理训练集
        train = self._process_dir_train(self.train_dir)
        # 处理测试集
        query, gallery = self._process_dir_test(self.query_dir, self.gallery_dir)

        if verbose:
            print("=> Celeb dataset loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(
            self.train)

        # =====================================================
        # 【核心修复补丁】
        # 即使 Celeb 数据集可能本身有多个相机，为了安全起见（防止 camid 映射后数量不够），
        # 强制将摄像头数量设为至少 2 个。
        # 配合测试集的 Q=0/G=1 策略，防止 CUDA 越界。
        # =====================================================
        if self.num_train_cams < 2:
            self.num_train_cams = 2

        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(
            self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(
            self.gallery)

    def _check_before_run(self):
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))

    def _process_dir_train(self, dir_path):
        """ 训练集：映射 ID，替换 Mask 后缀 """
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        if len(img_paths) == 0:
            img_paths = glob.glob(osp.join(dir_path, '*.png'))
        img_paths.sort()

        pid_container = set()
        clothes_container = set()
        cam_container = set()

        for img_path in img_paths:
            filename = osp.basename(img_path)
            parts = filename.split('_')
            pid = int(parts[0])
            clothes_id = int(parts[1])
            camid = int(parts[2].split('.')[0])

            pid_container.add(pid)
            clothes_container.add(clothes_id)
            cam_container.add(camid)

        pid_container = sorted(pid_container)
        clothes_container = sorted(clothes_container)
        cam_container = sorted(cam_container)

        # 建立映射
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        clothes2label = {clothes_id: label for label, clothes_id in enumerate(clothes_container)}
        cam2label = {cam: label for label, cam in enumerate(cam_container)}

        dataset = []
        for img_path in img_paths:
            filename = osp.basename(img_path)
            parts = filename.split('_')
            pid = int(parts[0])
            clothes = int(parts[1])
            camid = int(parts[2].split('.')[0])

            # 使用映射后的 ID
            pid = pid2label[pid]
            clothes_id = clothes2label[clothes]
            camid = cam2label[camid]

            # Mask 路径处理
            seg_path = os.path.join(dir_path + '-mask', filename)
            seg_path = seg_path.replace('.jpg', '.png')

            dataset.append((img_path, pid, camid, clothes_id, seg_path))

        return dataset

    def _process_dir_test(self, query_path, gallery_path):
        """ 测试集：Query=0, Gallery=1 策略 """
        query_img_paths = glob.glob(osp.join(query_path, '*.jpg')) + glob.glob(osp.join(query_path, '*.png'))
        gallery_img_paths = glob.glob(osp.join(gallery_path, '*.jpg')) + glob.glob(osp.join(gallery_path, '*.png'))

        query_img_paths.sort()
        gallery_img_paths.sort()

        query_dataset = []
        gallery_dataset = []

        # 处理 Query -> CamID 0
        for img_path in query_img_paths:
            filename = osp.basename(img_path)
            parts = filename.split('_')
            pid = int(parts[0])
            clothes_id = int(parts[1])

            camid = 0

            seg_path = os.path.join(query_path + '-mask', filename)
            seg_path = seg_path.replace('.jpg', '.png')

            query_dataset.append((img_path, pid, camid, clothes_id, seg_path))

        # 处理 Gallery -> CamID 1
        for img_path in gallery_img_paths:
            filename = osp.basename(img_path)
            parts = filename.split('_')
            pid = int(parts[0])
            clothes_id = int(parts[1])

            camid = 1

            seg_path = os.path.join(gallery_path + '-mask', filename)
            seg_path = seg_path.replace('.jpg', '.png')

            gallery_dataset.append((img_path, pid, camid, clothes_id, seg_path))

        return query_dataset, gallery_dataset