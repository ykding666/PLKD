import torch
import torch.nn as nn
import numpy as np
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from collections import OrderedDict
from utils import prompt_augmentations
_tokenizer = _Tokenizer()
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts): 
        x = prompts + self.positional_embedding.type(self.dtype) 
        x = x.permute(1, 0, 2)  # NLD -> LND 
        x = self.transformer(x) 
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype) 

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection 
        return x


class SEFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim * 2, dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 4, dim),
            nn.Sigmoid()
        )
    def forward(self, x1, x2):
        x = torch.cat([x1, x2], dim=1)  # [B, 2*dim]
        w = self.fc(x)                  # [B, dim], 每个通道都有融合权重
        return w * x1 + (1 - w) * x2    # 自适应融合


class build_transformer(nn.Module):
    def __init__(self, num_classes, camera_num, view_num, cfg):
        super(build_transformer, self).__init__()
        self.model_name = cfg.MODEL.NAME
        self.cos_layer = cfg.MODEL.COS_LAYER
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT


        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
            self.in_planes_proj = 512
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024
        self.num_classes = num_classes
        self.camera_num = camera_num
        self.view_num = view_num
        self.sie_coe = cfg.MODEL.SIE_COE

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)
        self.classifier_proj = nn.Linear(self.in_planes_proj, self.num_classes, bias=False)
        self.classifier_proj.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        self.bottleneck_proj = nn.BatchNorm1d(self.in_planes_proj)
        self.bottleneck_proj.bias.requires_grad_(False)
        self.bottleneck_proj.apply(weights_init_kaiming)

        self.h_resolution = int((cfg.INPUT.SIZE_TRAIN[0]-16)//cfg.MODEL.STRIDE_SIZE[0] + 1)
        self.w_resolution = int((cfg.INPUT.SIZE_TRAIN[1]-16)//cfg.MODEL.STRIDE_SIZE[1] + 1)
        self.vision_stride_size = cfg.MODEL.STRIDE_SIZE[0]
        clip_model = load_clip_to_cpu(self.model_name, self.h_resolution, self.w_resolution, self.vision_stride_size)
        clip_model.to("cuda")

        self.image_encoder = clip_model.visual


        if cfg.MODEL.SIE_CAMERA and cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(camera_num * view_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_CAMERA:
            self.cv_embed = nn.Parameter(torch.zeros(camera_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(view_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(view_num))

        dataset_name = cfg.DATASETS.NAMES
        self.prompt_learner = PromptLearner(num_classes, dataset_name, clip_model.dtype, clip_model.token_embedding)
        self.text_encoder = TextEncoder(clip_model)

        # self.fusion_module = GatedFusionModule(feature_dim=self.in_planes)
        # self.fusion_se = SEFusion(self.in_planes)
        # self.fusion_bn = nn.BatchNorm1d(self.in_planes)
        # self.fusion_bn.bias.requires_grad_(False)
        # self.fusion_bn.apply(weights_init_kaiming)

    def forward(self, x = None, label=None, get_image = False, get_text = False, cam_label= None,
                view_label=None, cloth_label =None):
        if get_text == True:
            # prompts = self.prompt_learner(label, cloth_label)
            prompts = self.prompt_learner(label)

            text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)

            return text_features


            # return text_features

        if get_image == True:
            image_features_last, image_features, image_features_proj = self.image_encoder(x)
            if self.model_name == 'RN50':
                return image_features_proj[0]
            elif self.model_name == 'ViT-B-16':
                return image_features_proj[:,0]

        if self.model_name == 'RN50':
            image_features_last, image_features, image_features_proj = self.image_encoder(x)
            img_feature_last = nn.functional.avg_pool2d(image_features_last, image_features_last.shape[2:4]).view(x.shape[0], -1)
            img_feature = nn.functional.avg_pool2d(image_features, image_features.shape[2:4]).view(x.shape[0], -1)
            img_feature_proj = image_features_proj[0]

        elif self.model_name == 'ViT-B-16':
            if cam_label != None and view_label!=None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label * self.view_num + view_label]
            elif cam_label != None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label]
            elif view_label!=None:
                cv_embed = self.sie_coe * self.cv_embed[view_label]
            else:
                cv_embed = None
            # image_features_last, image_features, image_features_proj = self.image_encoder(x, cv_embed)

            features_dict = self.image_encoder(x, cv_embed)
            image_features_last = features_dict["global_feature"]  # 对应您原来的 x12 [128,211,768]
            image_features = features_dict["bio_feature"]  # 对应您原来的 bio_patch  [128,211,768]
            image_features_proj = features_dict["global_feature_proj"]  # 对应您原来的 xproj [128,211,512]


            img_feature_last = image_features_last[:,0] #[128,768]
            img_feature = image_features[:,0]  #[128,768]
            img_feature_proj = image_features_proj[:,0] #[128,512]


        feat = self.bottleneck(img_feature)
        feat_proj = self.bottleneck_proj(img_feature_proj)
        # fusion_feat = self.bottleneck(fused_feature)

        ##########
        feat_last = self.bottleneck(img_feature_last)


        if self.training:
            cls_score = self.classifier(feat)
            cls_score_proj = self.classifier_proj(feat_proj)

            cls_last_score = self.classifier(feat_last)

            return [cls_score, cls_score_proj,cls_last_score], \
                   [img_feature_last, img_feature, img_feature_proj], img_feature_proj

        else:
            if self.neck_feat == 'after':
                # print("Test with feature after BN")
                # return torch.cat([feat, feat_proj], dim=1)
                return torch.cat([feat, feat_proj, feat_last], dim=1)
            else:
                # return torch.cat([img_feature, img_feature_last, img_feature_proj], dim=1)

                # 多数用这个
                return torch.cat([img_feature,img_feature_last], dim=1)

                # return torch.cat([img_feature_last], dim=1)




    # def load_param(self, trained_path):
    #     param_dict = torch.load(trained_path)
    #     for i in param_dict:
    #         self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
    #     print('Loading pretrained model from {}'.format(trained_path))

    def load_param(self, model_path):
        param_dict = torch.load(model_path)
        model_dict = self.state_dict()
        # 只加载匹配的参数
        param_dict = {k: v for k, v in param_dict.items() if k in model_dict}
        model_dict.update(param_dict)
        self.load_state_dict(model_dict, strict=False)

    # def load_param_finetune(self, model_path):
    #     param_dict = torch.load(model_path)
    #     for i in param_dict:
    #         self.state_dict()[i].copy_(param_dict[i])
    #     print('Loading pretrained model for finetuning from {}'.format(model_path))


def make_model(cfg, num_class, camera_num, view_num):
    model = build_transformer(num_class, camera_num, view_num, cfg)
    return model

import ssl
ssl._create_default_https_context = ssl._create_unverified_context
from .clip import clip
def load_clip_to_cpu(backbone_name, h_resolution, w_resolution, vision_stride_size):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict(), h_resolution, w_resolution, vision_stride_size)

    return model

class PromptLearner1(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()
        if dataset_name == "VehicleID" or dataset_name == "veri":
            ctx_init = "A photo of a X X X X vehicle."
        else:
            ctx_init = "A photo of a X X X X person."
            # ctx_init = "A photo of a X X X X clothes changing person."
            # ctx_init = "A photo of a X X X X person who may be changing clothes."
            # ctx_init = "A photo of a X X X X  person wearing different clothes."


        ctx_dim = 512
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        n_ctx = 4

        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)


        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx: , :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, label, cloth_label=None):
        cls_ctx = self.cls_ctx[label]
        b = label.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1)
        suffix = self.token_suffix.expand(b, -1, -1)

        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                cls_ctx,     # (n_cls, n_ctx, dim)
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        )

        return prompts


class PromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()

        print("Initializing Final Definitive PromptLearner for CC-ReID.")

        # --- 1. 模板定义与编码 ---
        # 使用包含所有部分的完整模板作为基准
        ctx_init = "An identity of X X X X with clothing Y Y Y Y."
        ctx_init = ctx_init.replace("_", " ")

        # --- 2. (核心修正) 创建并保存名为 tokenized_prompts 的单一属性 ---
        # 这将彻底解决您反复遇到的 AttributeError
        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        self.tokenized_prompts = tokenized_prompts

        # --- 3. 内部参数和固定的模板向量 ---
        self.n_id_ctx = 4
        self.n_cloth_ctx = 4
        self.ctx_dim = 512
        self.dtype = dtype

        with torch.no_grad():
            embedding = token_embedding(self.tokenized_prompts).type(self.dtype)

        self.register_buffer("token_prefix", embedding[:, :4, :])
        self.register_buffer("token_infix", embedding[:, 4 + self.n_id_ctx: 4 + self.n_id_ctx + 4, :])
        self.register_buffer("token_suffix", embedding[:, 4 + self.n_id_ctx + 4 + self.n_cloth_ctx:, :])

        # --- 4. 可学习参数 ---
        # 身份令牌库
        id_vectors = torch.empty(num_class, self.n_id_ctx, self.ctx_dim, dtype=self.dtype)
        nn.init.normal_(id_vectors, std=0.02)
        # 保持和您原始代码一样的属性名 self.cls_ctx，以防万一
        self.cls_ctx = nn.Parameter(id_vectors)

        # 动态服装令牌库
        self.cloth_ctx = nn.ParameterDict()

        # (核心优化) 创建一个可学习的“通用服装”令牌，用于替换之前的零向量填充
        generic_cloth_vec = torch.empty(1, self.n_cloth_ctx, self.ctx_dim, dtype=self.dtype)
        nn.init.normal_(generic_cloth_vec, std=0.02)
        self.generic_cloth_ctx = nn.Parameter(generic_cloth_vec)

    def forward(self, label, cloth_label=None):
        # forward函数签名与您主模型调用时一致
        b = label.shape[0]
        id_vec = self.cls_ctx[label]  # 使用 self.cls_ctx

        prefix = self.token_prefix.expand(b, -1, -1)
        infix = self.token_infix.expand(b, -1, -1)
        suffix = self.token_suffix.expand(b, -1, -1)

        # 模式一：Stage 1 训练，传入了 cloth_label
        if cloth_label is not None:
            # 动态创建服装令牌
            for cid in cloth_label.tolist():
                cid_str = str(cid)
                if cid_str not in self.cloth_ctx:
                    new_cloth_vec = torch.empty(self.n_cloth_ctx, self.ctx_dim, dtype=self.dtype)
                    nn.init.normal_(new_cloth_vec, std=0.02)
                    self.cloth_ctx[cid_str] = nn.Parameter(new_cloth_vec.to(label.device))

            # 批量取出服装向量并拼接成“完整提示”
            cloth_vec = torch.stack([self.cloth_ctx[str(cid)] for cid in cloth_label.tolist()], dim=0)
            prompts = torch.cat([prefix, id_vec, infix, cloth_vec, suffix], dim=1)

        # 模式二：Stage 2 预计算，未传入 cloth_label
        else:
            # 使用可学习的“通用服装”占位符来构建“身份提示”，同时对齐维度
            generic_cloth_vec_expanded = self.generic_cloth_ctx.expand(b, -1, -1)
            prompts = torch.cat([prefix, id_vec, infix, generic_cloth_vec_expanded, suffix], dim=1)

        # 最终只返回一个 prompts 张量，其长度永远与 self.tokenized_prompts 匹配
        return prompts


class PromptLearner3(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()

        print("Initializing Minimalist PromptLearner with Generic Clothing Regularization.")

        # --- 1. 使用解耦思想的模板，但只解耦出“身份”和“通用服装” ---
        ctx_init = "An identity of X X X X with clothing Y Y Y Y."
        ctx_init = ctx_init.replace("_", " ")

        self.tokenized_prompts = clip.tokenize(ctx_init).cuda()

        self.n_id_ctx = 4
        self.n_cloth_ctx = 4
        self.ctx_dim = 512

        with torch.no_grad():
            embedding = token_embedding(self.tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :4, :])
        self.register_buffer("token_infix", embedding[:, 4 + self.n_id_ctx: 4 + self.n_id_ctx + 4, :])
        self.register_buffer("token_suffix", embedding[:, 4 + self.n_id_ctx + 4 + self.n_cloth_ctx:, :])

        # --- 2. 可学习参数现在只有两个 ---
        # 身份令牌库
        id_vectors = torch.empty(num_class, self.n_id_ctx, self.ctx_dim, dtype=dtype)
        nn.init.normal_(id_vectors, std=0.02)
        self.id_ctx = nn.Parameter(id_vectors)

        # 全局共享的“通用服装”令牌
        generic_cloth_vec = torch.empty(1, self.n_cloth_ctx, self.ctx_dim, dtype=dtype)
        nn.init.normal_(generic_cloth_vec, std=0.02)
        self.generic_cloth_ctx = nn.Parameter(generic_cloth_vec)

    def forward(self, label, cloth_label=None):  # cloth_label参数保留，但不再使用
        """
        这个forward函数现在逻辑唯一，始终使用“通用服装”令牌。
        """
        b = label.shape[0]
        id_vec = self.id_ctx[label]

        # 准备模板的固定部分
        prefix = self.token_prefix.expand(b, -1, -1)
        infix = self.token_infix.expand(b, -1, -1)
        suffix = self.token_suffix.expand(b, -1, -1)

        # 准备全局共享的“通用服装”令牌
        generic_cloth_vec = self.generic_cloth_ctx.expand(b, -1, -1)

        # 拼接成最终的提示
        prompts = torch.cat([prefix, id_vec, infix, generic_cloth_vec, suffix], dim=1)

        return prompts
