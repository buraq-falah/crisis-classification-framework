import os
import random
import numpy as np
from PIL import Image, ImageFile
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
import torchvision.transforms as T
from models import MMD
from args import get_args
import clip
from dd import CrisisMMDataset2
from process import clean_text
import warnings
import pandas as pd
import io
import matplotlib.pyplot as plt

# Comet ML integration
from comet_ml import start
from comet_ml.integration.pytorch import log_model

experiment = start(
    api_key="Vl8ms2C25HDR2aTdSylFgYRmZ",
    project_name="only_text_without_SF",
    workspace="buraq-aljbouri"
)

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore")

class UpdatedCrisisMMDataset(Dataset):
    def __init__(self, updated_data=None, preprocess=None):
        self.data = updated_data
        self.length = len(updated_data)
        self.preprocess = preprocess

    def __getitem__(self, idx):
        data = self.data[idx]
        try:
            with Image.open(data["path_image"]).convert("RGB") as img:
                image = self.preprocess(img)
        except Exception as e:
            print(f"[WARNING] Failed to load image: {data['path_image']} — skipping.")
            return self.__getitem__((idx + 1) % len(self.data))

        return {
            "image": image,
            "text": data["text"],
            "label": torch.tensor(data["label"], dtype=torch.long),
            "path_image": data["path_image"]
        }

    def __len__(self):
        return self.length

def train_and_evaluate(model, train_loader, test_loader, device, num_epochs=7, l1_lambda=0.01):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=4e-5, eps=2e-8, weight_decay=0.00001)
    scaler = GradScaler()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    for epoch in range(num_epochs):
        model.train()
        correct, total, running_loss = 0, 0, 0.0

        for data in train_loader:
            images = data['image'].to(device)
            labels = data['label'].to(device)
            texts = clip.tokenize(data['text'], truncate=True).to(device)

            optimizer.zero_grad()
            with autocast():
                outputs = model(images, texts, task='crisis')
                # 1. حساب خسارة التصنيف الأساسية
                classification_loss = criterion(outputs, labels)

                # 2. التأكد من وجود FeatureSelector وحساب L1 Loss
                # هذه الخطوة تتطلب أن يكون لديك 'feature_selector' في نموذج MMD
                if hasattr(model, 'feature_selector') and hasattr(model.feature_selector, 'feature_weights'):
                    l1_loss = l1_lambda * torch.sum(torch.abs(model.feature_selector.feature_weights))
                else:
                    l1_loss = 0.0 # إذا لم يكن موجودًا، تكون الخسارة صفر

                # 3. دمج الخسارتين
                total_loss = classification_loss + l1_loss

            # 4. عمل backward على الخسارة الإجمالية
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # تسجيل الخسارة الإجمالية للمراقبة
            running_loss += total_loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_accuracy = 100 * correct / total
        avg_loss = running_loss / len(train_loader)

        experiment.log_metric("Loss/Total_Train", avg_loss, step=epoch)
        experiment.log_metric("Accuracy/Train", train_accuracy, step=epoch)
        print(f"Epoch {epoch+1}/{num_epochs} -> Train Accuracy: {train_accuracy:.2f}%, Avg Loss: {avg_loss:.4f}")

        # --- Evaluation part starts here ---
        model.eval()
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for data in test_loader:
                images = data['image'].to(device)
                labels = data['label'].to(device)
                texts = clip.tokenize(data['text'], truncate=True).to(device)

                outputs = model(images, texts, task='crisis')
                _, predicted = torch.max(outputs.data, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Check if any samples were processed
        if total == 0:
            print("Warning: No samples processed in test set for this epoch.")
            continue # Skip to the next epoch

        test_accuracy = 100 * correct / total
        
        # --- MODIFICATION START ---
        
        # Calculate Weighted metrics
        precision_w, recall_w, f1_weighted, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        
        # Calculate Macro metrics
        precision_m, recall_m, f1_macro, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro', zero_division=0
        )

        print(f"  Test Accuracy: {test_accuracy:.2f}% | F1-Weighted: {f1_weighted:.4f} | F1-Macro: {f1_macro:.4f}")

        # Log all metrics to Comet ML
        experiment.log_metric("Accuracy/Test", test_accuracy, step=epoch)
        experiment.log_metric("Precision/Weighted_Test", precision_w, step=epoch)
        experiment.log_metric("Recall/Weighted_Test", recall_w, step=epoch)
        experiment.log_metric("F1/Weighted_Test", f1_weighted, step=epoch)
        experiment.log_metric("F1/Macro_Test", f1_macro, step=epoch)

        # --- MODIFICATION END ---
        
        # Confusion Matrix logging remains the same
        cm = confusion_matrix(all_labels, all_preds)
        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, text_kw={"fontsize": 18})  # numbers in cells bigger
        ax.set_xlabel('Predicted label', fontsize=20)
        ax.set_ylabel('True label', fontsize=20)
        ax.set_title(f'Confusion Matrix Epoch {epoch + 1}', fontsize=18)
        ax.tick_params(axis='both', labelsize=18)  # axis tick labels bigger


        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        experiment.log_image(buf, name=f"conf_matrix_epoch{epoch + 1}")
        plt.close()

        scheduler.step()

    print("Training complete.")
# def correct_labels(model, dataloader, device, threshold=0.9, log_file="corrected_labels_log.csv"):
#     model.eval()
#     corrected_data = []
#     corrections_log = []
#     num_corrected = 0

#     with torch.no_grad():
#         for data in dataloader:
#             images = data['image'].to(device)
#             texts = clip.tokenize(data['text'], truncate=True).to(device)
#             labels = data['label']

#             outputs = model(images, texts, task='crisis')
#             probs = torch.softmax(outputs, dim=1)
#             conf, preds = torch.max(probs, dim=1)

#             for i in range(len(labels)):
#                 original_label = labels[i].item()
#                 predicted_label = preds[i].item()
#                 confidence = conf[i].item()
#                 path = data['path_image'][i]

#                 sample = {
#                     'path_image': path,
#                     'text': data['text'][i],
#                     'label': original_label
#                 }

#                 if predicted_label != original_label and confidence >= threshold:
#                     print(f"[CORRECTED] {os.path.basename(path)}: {original_label} → {predicted_label} (conf: {confidence:.2f})")
#                     sample['label'] = predicted_label
#                     num_corrected += 1
#                     corrections_log.append([os.path.basename(path), original_label, predicted_label, confidence])

#                 corrected_data.append(sample)

#     print(f"[INFO] Total corrected samples: {num_corrected} (threshold={threshold})")

#     if corrections_log:
#         df = pd.DataFrame(corrections_log, columns=["image", "original_label", "corrected_label", "confidence"])
#         df.to_csv(log_file, index=False)
#         print(f"[LOG] Corrections saved to {log_file}")

#     return corrected_data

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = get_args()
    args.fusion_method = "cat"
    args.mode = "only_text"
    args.epochs = 11
    args.learning_rate = 4e-5
    args.dropout_rate = 0.2
    args.hidden_sizes = 512

    clip_model, preprocess = clip.load("ViT-L/14", device=device)
    model = MMD(clip_model, args.fusion_method, args.mode, args.hidden_sizes, args.dropout_rate).to(device)

    train_set = CrisisMMDataset2()
    train_set.initialize(args, phase="train", shuffle=True)
    test_set = CrisisMMDataset2()
    test_set.initialize(args, phase="test", shuffle=False)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    print(f"# Training samples: {len(train_set)}, # Testing samples: {len(test_set)}")
    experiment.log_other("Data Info", f"Train samples: {len(train_set)}, Test samples: {len(test_set)}")

    train_and_evaluate(model, train_loader, test_loader, device, num_epochs=args.epochs)

    # corrected_data = correct_labels(model, train_loader, device, threshold=0.9)

    # corrected_dataset = UpdatedCrisisMMDataset(updated_data=corrected_data, preprocess=preprocess)
    # corrected_loader = DataLoader(corrected_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    # print("[INFO] Retraining with corrected data...")
    # train_and_evaluate(model, corrected_loader, test_loader, device, num_epochs=5)

    experiment.end()
    print("✅ All stages completed.")
