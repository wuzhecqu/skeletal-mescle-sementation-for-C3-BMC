import numpy as np
import os, math
os.environ["KMP_DUPLICATE_LIB_OK"]='TRUE'
import matplotlib.pyplot as plt
import pandas as pd
import torch, tqdm
import monai
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as BaseDataset
from prettytable import PrettyTable

class TestDataset(BaseDataset):
    # CLASSES = ['background', 'aorta', "ec", "esophagus", "lym_lymph_gland", "pericardium"]
    # CLASSES = ['background', 'afs', "cz", "pz", "tz"]
    CLASSES = ["background", "CTV"]
    def __init__(self, gt_path, txt_dir, classes=None):
        with open(txt_dir, "r") as f:
            self.ids = f.read().splitlines()
        self.gt_fps = [os.path.join(gt_path, image_id + ".png") for image_id in self.ids]
        self.Pre_fps = [os.path.join(gt_path, image_id + ".png") for image_id in self.ids]

        # 将str名称转换为掩码上的类值
        self.class_values = [self.CLASSES.index(cls) for cls in classes]  #cls:  bladder,cancer,rectum,urethra,uterus,vagina
        print(self.class_values)  #[0, 1, 2, 3, 4, 5, 6]



    def __getitem__(self, i):

        # read data2     UltraLight_VM_UNet_pred_out  deep_pred_out  U2Net_pred_out    vmunet     最终结果UltraLight_VM_UNetatten
        Pre_mask = np.array(Image.open(self.gt_fps[i].replace("MASK_DAYU0", "predout/our_unetgaixiaorong2wai")))  #our_gaiultra   MASK_DAYU0  muscle_png
        gt_mask = np.array(Image.open(self.gt_fps[i]))

        # 从面具中提取特定类别（例如汽车),两行代码的目的是将class_values中要求的类转为oneHot
        gt_masks = [(gt_mask == v) for v in self.class_values]
        gt_mask = np.stack(gt_masks, axis=-1).astype('float')

        Pre_masks = [(Pre_mask == v) for v in self.class_values]
        Pre_mask = np.stack(Pre_masks, axis=-1).astype('float')
        # print(Pre_mask.shape, gt_mask.shape)

        return Pre_mask.transpose(2,0,1), gt_mask.transpose(2,0,1)

    def __len__(self):
        return len(self.ids)


class PixMeter(object):
    """计算各个类的像素混淆矩阵"""
    def __init__(self, numClass = 2):
        self.reset(numClass)
        self.numClass = numClass
    def reset(self, numClass = 2):
        # tp, fp, tn, fn
        self.mx = torch.zeros((numClass, 4))
    def update(self, matrix):
        for i in range(self.numClass):
            # matrix[0]是取批次，设定的batchsize是1，因此直接取零维
            self.mx[i][0] = self.mx[i][0] + matrix[0][i][0]
            self.mx[i][1] = self.mx[i][1] + matrix[0][i][1]
            self.mx[i][2] = self.mx[i][2] + matrix[0][i][2]
            self.mx[i][3] = self.mx[i][3] + matrix[0][i][3]


class HausdorffMeter(object):
    """计算各个类的豪斯多夫距离"""
    def __init__(self, classes = 2):
        self.reset(classes)
        self.numClass = classes

    def reset(self, classes = 2):
        # 创建HD计算器 和 num数量计数器
        self.hds = torch.zeros(classes)
        self.num = torch.zeros(classes)
        self.HDlist = [[], []]

    def update(self, matrix):
        for i in range(self.numClass):
            # 判断是否有nan和inf，matrix[0][i]是取各类的HD值,matrix维度为(1,6)
            if math.isinf(matrix[0][i]) or math.isnan(matrix[0][i]):
                pass
            else:
                self.hds[i] = self.hds[i] + matrix[0][i]
                self.num[i] += 1


if __name__ == "__main__":

    # CLASSES = ['background', 'afs', "cz", "pz", "tz"]
    CLASSES = ["background", "CTV"]

    gt_path = "MASK_DAYU0"
    valid_txt_dir = "./testmask.txt"
    # gt_path = "muscle_png"
    # valid_txt_dir = "./test.txt"
    batch_size = 1
    table_title = "model: swin_unet"

    # 加载数据
    valid_dataset = TestDataset(gt_path, valid_txt_dir, classes=CLASSES)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # 初始化对象
    result_metrics = PixMeter(len(CLASSES))
    result_HD = HausdorffMeter(len(CLASSES))
    for pre, gt in tqdm.tqdm(valid_loader):
        # 计算混淆矩阵，返回为 批次-类别-混淆矩阵， include_background表示包括背景

        matrix = monai.metrics.get_confusion_matrix(pre, gt, include_background=True)
        # 计算豪斯多夫距离
        HDs = monai.metrics.compute_hausdorff_distance(pre, gt, include_background=True, percentile= 95)
        # 更新计数器
        result_HD.update(HDs)
        result_metrics.update(matrix)

    # 获取计算器的数据
    rm = result_metrics.mx.numpy()
    hd = result_HD.hds.numpy()
    hd_num = result_HD.num.numpy()

    # 初始化计分板表格
    tb = PrettyTable()
    tb.title = table_title
    tb.field_names = ["Class", "Dice", "Iou", "Sensitivity", "PPV","HDS"]
    # 根据计数统计每个类的指标
    for cls in range(len(CLASSES)):
        # result_metrics: tp-0, fp-1, tn-2, fn-3
        # Dice = 2TP/(FP + FN + 2TP)
        dice = 2.0 * rm[cls][0] / (rm[cls][1] + rm[cls][3] + 2.0 * rm[cls][0])
        # Iou = TP/(FP + FN + TP)
        Iou = rm[cls][0] / (rm[cls][1] + rm[cls][3] + rm[cls][0])
        # Sensitivity = TP/(TP+FN)
        Sensitivity = rm[cls][0] / (rm[cls][0] + rm[cls][3])
        # PPV = TP/(TP+FP)
        PPV = rm[cls][0] / (rm[cls][0] + rm[cls][1])
        # HD95 = （HD/图像数量）*0.95
        HD95 = (hd[cls] / hd_num[cls]) 
        tb.add_row([CLASSES[cls], "%.4f" % dice, "%.4f" % Iou, "%.4f" % Sensitivity, "%.4f" % PPV, "%.4f" % HD95])
    print(tb)
    #print("tp:{} fp:{} tn:{} fn:{}".format(ec_metrics[0], ec_metrics[1], ec_metrics[2], ec_metrics[3]))