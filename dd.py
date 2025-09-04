import os
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import clip
from process import clean_text

# Fixed label map
labels_map = {
    'damaged_infrastructure': 0,
    'damaged_nature': 1,
    'fires': 2,
    'flood': 3,
    'human_damage': 4,
    'non_damage': 5
}

class CrisisMMDataset2(Dataset):
    def initialize(self, opt, phase='train', task=None, shuffle=False, consistent_only=False):
        self.opt = opt
        self.shuffle = shuffle
        self.dataset_root = self.opt.data_root
        self.label_map = labels_map
        self.phase = phase
        self.data_list = []

        # Preload data
        self.load_data()

        if self.shuffle:
            np.random.default_rng(seed=0).shuffle(self.data_list)

        # Truncate to max dataset size
        self.data_list = self.data_list[:self.opt.max_dataset_size]

        # Load CLIP model & preprocessing
        self.clip_model, self.preprocess = clip.load("ViT-L/14", device="cpu")

    def load_data(self):
        all_samples = []

        for class_name in os.listdir(self.dataset_root):
            class_path = os.path.join(self.dataset_root, class_name)
            if not os.path.isdir(class_path):
                continue

            image_folder = os.path.join(class_path, 'images')
            text_folder = os.path.join(class_path, 'text')

            for fname in os.listdir(image_folder):
                if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue

                img_path = os.path.join(image_folder, fname)
                txt_path = os.path.join(text_folder, fname.rsplit('.', 1)[0] + ".txt")

                if not os.path.exists(txt_path):
                    continue

                with open(txt_path, "r", encoding="utf-8") as f:
                    text = f.read().strip()

                all_samples.append({
                    "path_image": img_path,
                    "text": clean_text(text),
                    "text_tokens": clip.tokenize(clean_text(text),truncate=True),
                    "label_str": class_name,
                    "label": self.label_map[class_name],
                    "image_id": fname.rsplit('.', 1)[0],
                    "text_id": fname.rsplit('.', 1)[0]
                })

        # Split 80/20 train/test
        random.seed(42)
        random.shuffle(all_samples)
        split_index = int(0.9 * len(all_samples))
        if self.phase == 'train':
            self.data_list = all_samples[:split_index]
        else:
            self.data_list = all_samples[split_index:]

    def __getitem__(self, index):
        data = self.data_list[index]
        to_return = {k: v for k, v in data.items()}
        with Image.open(data["path_image"]).convert("RGB") as img:
            image = self.preprocess(img)
        to_return["image"] = image
        return to_return

    def __len__(self):
        return len(self.data_list)

    def name(self):
        return "CrisisMMDataset2"

# import os
# import random
# import numpy as np
# from PIL import Image, UnidentifiedImageError # تأكد من استيراد UnidentifiedImageError
# import torch
# from torch.utils.data import Dataset
# import clip
# from process import clean_text

# # Fixed label map
# labels_map = {
#     'damaged_infrastructure': 0,
#     'damaged_nature': 1,
#     'fires': 2,
#     'flood': 3,
#     'human_damage': 4,
#     'non_damage': 5
# }

# class CrisisMMDataset2(Dataset):
#     def initialize(self, opt, phase='train', task=None, shuffle=False, consistent_only=False):
#         self.opt = opt
#         self.shuffle = shuffle
#         self.dataset_root = self.opt.data_root
#         self.label_map = labels_map
#         self.phase = phase
#         self.data_list = []

#         self.load_data()

#         if self.shuffle:
#             np.random.default_rng(seed=0).shuffle(self.data_list)
        
#         # لا نحتاج لـ max_dataset_size هنا، لكن سنتركه
#         if hasattr(self.opt, 'max_dataset_size') and self.opt.max_dataset_size > 0:
#             self.data_list = self.data_list[:self.opt.max_dataset_size]

#         # دالة المعالجة المسبقة للصور ستأتي من سكربت التدريب
#         _, self.preprocess = clip.load("ViT-L/14", device="cpu")

#     def load_data(self):
#         all_samples = []
#         if not os.path.isdir(self.dataset_root):
#             print(f"خطأ: المسار '{self.dataset_root}' غير موجود.")
#             return

#         for class_name in os.listdir(self.dataset_root):
#             if class_name not in self.label_map: continue

#             class_path = os.path.join(self.dataset_root, class_name)
#             if not os.path.isdir(class_path): continue

#             image_folder = os.path.join(class_path, 'images')
#             text_folder = os.path.join(class_path, 'text')

#             if not os.path.isdir(image_folder) or not os.path.isdir(text_folder): continue
            
#             for fname in os.listdir(image_folder):
#                 if not fname.lower().endswith(('.jpg', '.jpeg', '.png')): continue

#                 img_path = os.path.join(image_folder, fname)
#                 txt_path = os.path.join(text_folder, fname.rsplit('.', 1)[0] + ".txt")

#                 if not os.path.exists(txt_path): continue

#                 with open(txt_path, "r", encoding="utf-8") as f:
#                     text = f.read().strip()

#                 all_samples.append({
#                     "path_image": img_path,
#                     "text": clean_text(text),
#                     "text_tokens": clip.tokenize(clean_text(text), truncate=True),
#                     "label_str": class_name,
#                     "label": self.label_map[class_name],
#                     "image_id": fname.rsplit('.', 1)[0],
#                     "text_id": fname.rsplit('.', 1)[0]
#                 })

#         random.seed(42)
#         random.shuffle(all_samples)
#         split_index = int(0.8 * len(all_samples))
#         if self.phase == 'train':
#             self.data_list = all_samples[:split_index]
#         else: # test
#             self.data_list = all_samples[split_index:]

#     # V--V--V--V--V  هذا هو التغيير الرئيسي الذي يجب التأكد من وجوده  V--V--V--V--V
#     def __getitem__(self, index):
#         if index >= len(self.data_list):
#             raise IndexError("مؤشر خارج النطاق في CrisisMMDataset2")
            
#         data_item = self.data_list[index]
#         img_path = data_item["path_image"]

#         try:
#             # محاولة فتح ومعالجة الصورة
#             with Image.open(img_path).convert("RGB") as img:
#                 image = self.preprocess(img)

#         except (OSError, IOError, UnidentifiedImageError) as e:
#             # إذا فشل تحميل الصورة (لأنها تالفة أو فارغة)
#             print(f"\n!!!!!!!!!!!!!!!!!!!!!!!!! WARNING !!!!!!!!!!!!!!!!!!!!!!!!!")
#             print(f"  ملف صورة تالف أو غير صالح، سيتم تخطيه: {img_path}")
#             print(f"  رسالة الخطأ: {e}")
#             print(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n")
            
#             # الحل: تحميل العينة التالية بدلاً منها لتجنب تعطل البرنامج
#             next_index = (index + 1) % len(self)
#             return self.__getitem__(next_index)
        
#         # إذا نجح كل شيء، استمر كالمعتاد
#         to_return = data_item.copy()
#         to_return["image"] = image
        
#         if to_return["text_tokens"].ndim > 1:
#             to_return["text_tokens"] = to_return["text_tokens"].squeeze(0)
            
#         return to_return
#     # ^--^--^--^--^  نهاية التغيير  ^--^--^--^--^

#     def __len__(self):
#         return len(self.data_list)

#     def name(self):
#         return "CrisisMMDataset2"