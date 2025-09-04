import clip
import torch
import torch.nn as nn
import torch.optim as optim
# طبقة اختيار الميزات
class FeatureSelector(nn.Module):
    def __init__(self, input_dim):
        super(FeatureSelector, self).__init__()
        # أوزان قابلة للتعلم لكل ميزة
        self.feature_weights = nn.Parameter(torch.ones(input_dim))

    def forward(self, x):
        # ضرب الميزات بالأوزان
        return x * self.feature_weights

class AdapterLayer(nn.Module):
    def __init__(self, input_dim, reduction_factor=4):
        super(AdapterLayer, self).__init__()
        self.down_proj = nn.Linear(input_dim, input_dim // reduction_factor)
        self.activation = nn.ReLU()
        self.up_proj = nn.Linear(input_dim // reduction_factor, input_dim)

    def forward(self, x):
        return self.up_proj(self.activation(self.down_proj(x))) + x

class MMD(nn.Module):
    def __init__(self, clip_model, fusion_method, mode, hidden_sizes, dropout_rates=0.2):
        super(MMD, self).__init__()
        self.fusion_method = fusion_method
        self.clip_model = clip_model
        self.mode = mode
        self.num_classes = {"task1": 2, "task2": 8, "task3": 3,"crisis": 6}
        self.adapter = AdapterLayer(1543)
        # طبقة اختيار الميزات
        self.feature_selector = FeatureSelector(1543)  # عدد الميزات بعد الدمج

        if self.mode in ["only_image", "only_text"]:
            self.classifier_models = nn.ModuleDict({
                task: nn.Sequential(
                    nn.Linear(1543, hidden_sizes),
                    nn.ReLU(),
                    nn.Dropout(dropout_rates),
                    nn.Linear(hidden_sizes, self.num_classes[task])
                ) for task in self.num_classes
            })
        elif self.mode == "text_and_image":
            if self.fusion_method == "cat":
                self.classifier_models = nn.ModuleDict({
                    task: nn.Sequential(
                        nn.Linear(1543, hidden_sizes),
                        nn.ReLU(),
                        nn.Dropout(dropout_rates),
                        nn.Linear(hidden_sizes, self.num_classes[task]),
                    ) for task in self.num_classes
                })

    def forward(self, images, texts, task):
        with torch.no_grad():
            image_features = self.clip_model.encode_image(images).to(torch.float32)
            text_features = self.clip_model.encode_text(texts).to(torch.float32)

            # الميزات الاصطناعية
            image_mean = image_features.mean(dim=1, keepdim=True)
            text_mean = text_features.mean(dim=1, keepdim=True)
            image_max, _ = image_features.max(dim=1, keepdim=True)
            text_max, _ = text_features.max(dim=1, keepdim=True)
            image_min, _ = image_features.min(dim=1, keepdim=True)
            text_min, _ = text_features.min(dim=1, keepdim=True)
            image_var = image_features.var(dim=1, keepdim=True)
            text_var = text_features.var(dim=1, keepdim=True)
            image_range = image_max - image_min
            text_range = text_max - text_min
            image_percentile_10 = torch.quantile(image_features, 0.10, dim=1, keepdim=True)
            text_percentile_10 = torch.quantile(text_features, 0.10, dim=1, keepdim=True)
            image_percentile_90 = torch.quantile(image_features, 0.90, dim=1, keepdim=True)
            text_percentile_90 = torch.quantile(text_features, 0.90, dim=1, keepdim=True)
            image_squared = image_features ** 2
            text_squared = text_features ** 2

            # دمج الميزات الأصلية والاصطناعية
            image_features = torch.cat([
                image_features, image_mean, image_max, image_min,
                image_var, image_range, image_percentile_10,
                image_percentile_90,image_squared
            ], dim=1)
            text_features = torch.cat([
                text_features, text_mean, text_max, text_min,
                text_var, text_range, text_percentile_10,
                text_percentile_90,text_squared
            ], dim=1)

        if self.mode == "only_image":
            x = image_features
        elif self.mode == "only_text":
            x = text_features
        elif self.mode == "text_and_image":
            if self.fusion_method == "cat":
                x = torch.cat([image_features, text_features], dim=1)
                x = self.adapter(x)
                x = self.feature_selector(x)
        return self.classifier_models[task](x)
# import clip
# import torch
# import torch.nn as nn

# # طبقاتك المساعدة (تبقى كما هي)
# class FeatureSelector(nn.Module):
#     def __init__(self, input_dim):
#         super(FeatureSelector, self).__init__()
#         self.feature_weights = nn.Parameter(torch.ones(input_dim))

#     def forward(self, x):
#         return x * self.feature_weights

# class AdapterLayer(nn.Module):
#     def __init__(self, input_dim, reduction_factor=4):
#         super(AdapterLayer, self).__init__()
#         self.down_proj = nn.Linear(input_dim, input_dim // reduction_factor)
#         self.activation = nn.ReLU()
#         self.up_proj = nn.Linear(input_dim // reduction_factor, input_dim)

#     def forward(self, x):
#         return self.up_proj(self.activation(self.down_proj(x))) + x

# # === فئة MMD المعدلة للتعلم متعدد المهام ===
# class MMD(nn.Module):
#     def __init__(self, clip_model, fusion_method, mode, hidden_sizes, dropout_rate, task_configs):
#         """
#         النسخة المعدلة التي تقبل إعدادات المهام بشكل ديناميكي.

#         Args:
#             clip_model: نموذج CLIP المحمل.
#             fusion_method (str): طريقة الدمج.
#             mode (str): نمط الإدخال.
#             hidden_sizes (int): حجم الطبقات المخفية.
#             dropout_rate (float): معدل التسرب.
#             task_configs (dict): قاموس يصف كل مهمة. 
#                                  مثال: {'task1': {'num_classes': 2}, 'task2': {'num_classes': 8}}
#         """
#         super(MMD, self).__init__()
#         self.fusion_method = fusion_method
#         self.clip_model = clip_model
#         self.mode = mode

#         # --- 1. حساب الأبعاد ديناميكيًا (بدلاً من الأرقام الثابتة) ---
#         # حجم ميزات CLIP الأصلية
#         clip_dim = self.clip_model.visual.output_dim # (e.g., 768 for ViT-L/14)
        
#         # عدد الميزات العددية (scalar) التي تضيفها لكل من الصورة والنص
#         num_scalar_features = 7 # (mean, max, min, var, range, p10, p90)
        
#         # حجم الميزات لكل موداليتي بعد هندسة الميزات
#         # (الميزات الأصلية + الميزات العددية + الميزات التربيعية)
#         single_modality_dim = clip_dim + num_scalar_features + clip_dim
        
#         # الحجم النهائي بعد دمج الصورة والنص
#         combined_dim = single_modality_dim * 2
        
#         print(f"--- MMD Model Initialized ---")
#         print(f"Dimension per modality after feature engineering: {single_modality_dim}")
#         print(f"Combined dimension for 'text_and_image' mode: {combined_dim}")
        
#         # --- 2. تهيئة الطبقات المشتركة باستخدام الأبعاد الديناميكية ---
#         self.adapter = AdapterLayer(combined_dim)
#         self.feature_selector = FeatureSelector(combined_dim)

#         # --- 3. بناء رؤوس التصنيف بناءً على task_configs المستلمة ---
#         self.classifier_models = nn.ModuleDict()
        
#         input_dim_for_classifier = 0
#         if self.mode in ["only_image", "only_text"]:
#             input_dim_for_classifier = single_modality_dim
#         elif self.mode == "text_and_image" and self.fusion_method == "cat":
#             input_dim_for_classifier = combined_dim
#         else:
#             raise ValueError(f"Mode {self.mode} or fusion method {self.fusion_method} not supported.")
            
#         for task_name, config in task_configs.items():
#             self.classifier_models[task_name] = nn.Sequential(
#                 nn.Linear(input_dim_for_classifier, hidden_sizes),
#                 nn.ReLU(),
#                 nn.Dropout(dropout_rate),
#                 nn.Linear(hidden_sizes, config['num_classes']),
#             )

#     # V--V--V--V--V  تم تعديل اسم المتغير هنا  V--V--V--V--V
#     def forward(self, images, texts, task_name):
#         """
#         دالة التمرير الأمامي. تستخدم 'task_name' لتحديد رأس التصنيف.
#         """
#         # تجميد CLIP أثناء استخلاص الميزات (ممارسة جيدة)
#         with torch.no_grad():
#             image_features = self.clip_model.encode_image(images).to(torch.float32)
#             text_features = self.clip_model.encode_text(texts).to(torch.float32)

#             # --- نفس منطق هندسة الميزات الممتاز الخاص بك ---
#             image_mean = image_features.mean(dim=1, keepdim=True)
#             text_mean = text_features.mean(dim=1, keepdim=True)
#             image_max, _ = image_features.max(dim=1, keepdim=True)
#             text_max, _ = text_features.max(dim=1, keepdim=True)
#             image_min, _ = image_features.min(dim=1, keepdim=True)
#             text_min, _ = text_features.min(dim=1, keepdim=True)
#             image_var = image_features.var(dim=1, keepdim=True)
#             text_var = text_features.var(dim=1, keepdim=True)
#             image_range = image_max - image_min
#             text_range = text_max - text_min
#             image_percentile_10 = torch.quantile(image_features, 0.10, dim=1, keepdim=True)
#             text_percentile_10 = torch.quantile(text_features, 0.10, dim=1, keepdim=True)
#             image_percentile_90 = torch.quantile(image_features, 0.90, dim=1, keepdim=True)
#             text_percentile_90 = torch.quantile(text_features, 0.90, dim=1, keepdim=True)
#             image_squared = image_features ** 2
#             text_squared = text_features ** 2

#             image_features = torch.cat([
#                 image_features, image_mean, image_max, image_min,
#                 image_var, image_range, image_percentile_10,
#                 image_percentile_90, image_squared
#             ], dim=1)
#             text_features = torch.cat([
#                 text_features, text_mean, text_max, text_min,
#                 text_var, text_range, text_percentile_10,
#                 text_percentile_90, text_squared
#             ], dim=1)

#         # دمج الميزات بناءً على النمط المحدد
#         if self.mode == "only_image":
#             x = image_features
#         elif self.mode == "only_text":
#             x = text_features
#         elif self.mode == "text_and_image":
#             if self.fusion_method == "cat":
#                 x = torch.cat([image_features, text_features], dim=1)
#                 # تطبيق الطبقات المشتركة
#                 x = self.adapter(x)
#                 x = self.feature_selector(x)
        
#         # استخدام رأس التصنيف الصحيح بناءً على task_name
#         # V--V--V--V--V  تم تعديل اسم المتغير هنا أيضًا  V--V--V--V--V
#         return self.classifier_models[task_name](x)