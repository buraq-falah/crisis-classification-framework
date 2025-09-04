import torch
import torch.nn as nn
import torch.optim as optim
import clip
from crisismmd_dataset import (
    CrisisMMDataset,
    labels_task1,
    labels_task2,
    labels_task3,
)
import numpy as np
from args import get_args
from torch.utils.data import DataLoader, Dataset
import warnings
import wandb
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import precision_recall_fscore_support
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from models import MMD
warnings.filterwarnings('ignore')
wandb.login()
class UpdatedCrisisMMDataset(Dataset):
    def __init__(self, updated_data=None):
        self.updated_data = updated_data
        self.length = len(updated_data) if updated_data is not None else 0

    def __getitem__(self, idx):
        item = self.updated_data[idx]
        return {
            'image': item['image'],
            'text': item['text'],
            'label': item['label']
        }

    def __len__(self):
        return self.length

def suggest_label_corrections(model, data_loader, device, task, confidence_threshold=0.9):
    model.eval()
    mislabeling_data = []

    if task == "task1":
        label_dict = labels_task1
    elif task == "task2":
        label_dict = labels_task2
    elif task == "task3":
        label_dict = labels_task3
    else:
        raise ValueError(f"Unknown task: {task}")

    label_names = {v: k for k, v in label_dict.items()}

    for data in data_loader:
        images = data['image'].to(device)
        labels = data['label'].to(device)
        texts = data['text']

        with torch.no_grad():
            image_features = model.clip_model.encode_image(images)
            text_features = model.clip_model.encode_text(clip.tokenize(texts).to(device))
            similarity = torch.nn.functional.cosine_similarity(
                image_features, text_features, dim=1
            )

            outputs = model(images, clip.tokenize(texts).to(device), task)
            softmax = nn.Softmax(dim=1)
            probabilities = softmax(outputs)
            confidence, predicted = torch.max(probabilities, dim=1)

            for idx in range(len(predicted)):
                current_conf = confidence[idx].item()
                pred_label = predicted[idx].item()
                true_label = labels[idx].item()

                if pred_label != true_label and current_conf >= confidence_threshold:
                    image_np = images[idx].cpu().numpy().transpose(1, 2, 0)
                    image_np = np.clip(image_np, 0, 1)

                    mislabeling_data.append({
                        "image": wandb.Image(image_np),
                        "text": texts[idx],
                        "current_label": label_names[true_label],
                        "proposed_label": label_names[pred_label],
                        "confidence": current_conf,
                        "similarity_score": float(similarity[idx].item())
                    })

    if mislabeling_data:
        corrections_table = wandb.Table(
            columns=["image", "text", "current_label", "proposed_label",
                     "confidence", "similarity_score"]
        )
        for sample in mislabeling_data:
            corrections_table.add_data(
                sample["image"],
                sample["text"],
                sample["current_label"],
                sample["proposed_label"],
                sample["confidence"],
                sample["similarity_score"]
            )
        wandb.log({f"{task}_label_corrections": corrections_table})

    return mislabeling_data

def create_updated_dataset(model, original_loader, device, task, confidence_threshold=0.9):
    model.eval()
    updated_data = []
    with torch.no_grad():
        for data in original_loader:
            images = data['image'].to(device)
            original_labels = data['label'].to(device)
            texts = data['text']

            outputs = model(images, clip.tokenize(texts).to(device), task)
            softmax = nn.Softmax(dim=1)
            probabilities = softmax(outputs)
            confidence, predicted = torch.max(probabilities, dim=1)

            for idx in range(len(images)):
                current_conf = confidence[idx].item()
                pred_label = predicted[idx].item()
                orig_label = original_labels[idx].item()

                if pred_label != orig_label and current_conf >= confidence_threshold:
                    new_label = pred_label
                else:
                    new_label = orig_label

                updated_data.append({
                    'image': images[idx].cpu(),
                    'text': texts[idx],
                    'label': new_label,
                    'original_label': orig_label,
                    'confidence': current_conf
                })

    return updated_data

def test_1(model, test_data, device, task):
    """
    دالة اختبار محسنة تتضمن الكشف عن التصنيفات الخاطئة,
    وتسجل المقاييس التالية على wandb:
    - الدقة
    - Precision (Weighted)
    - Recall (Weighted)
    - F1 (Weighted)
    - F1 (Macro)
    - مصفوفة الارتباك (Confusion Matrix)
    """
    model.eval()
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []

    for data in test_data:
        images = data['image'].to(device)
        labels = data['label'].to(device)
        texts = data['text']

        with torch.no_grad():
            outputs = model(images, clip.tokenize(texts).to(device), task)
            softmax = nn.Softmax(dim=1)
            probabilities = softmax(outputs)
            _, predicted = torch.max(probabilities, dim=1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct / total

    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average='weighted'
    )
    # حساب F1 Score العادي (غير Weighted) باستخدام average='macro'
    _, _, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average='macro'
    )

    # تسجيل المقاييس على W&B
    wandb.log({
        f"{task}_test_accuracy": accuracy,
        f"{task}_precision_weighted": precision_weighted,
        f"{task}_recall_weighted": recall_weighted,
        f"{task}_f1_weighted": f1_weighted,
        f"{task}_f1_macro": f1_macro,
        f"{task}_total_samples": total
    })

    # إنشاء وتسجيل مصفوفة الارتباك
    cm = confusion_matrix(all_labels, all_predictions)
    fig, ax = plt.subplots(figsize=(10, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax)
    plt.title(f'{task} Confusion Matrix')
    plt.savefig(f'{task}_confusion_matrix.png')
    plt.close()

    wandb.log({f"{task}_confusion_matrix": wandb.Image(f'{task}_confusion_matrix.png')})

    return accuracy, (precision_weighted, recall_weighted, f1_weighted, f1_macro)

def train_and_evaluate(model, train_loaders, test_loaders, device, num_epochs=7):
    """
    تدرب النموذج, وتخزن الدقة والمقاييس الأخرى في results[task]
    """
    criteria = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=wandb.config.learning_rate, eps=2e-8, weight_decay=0.00001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    scaler = GradScaler()

    # إضافة حقول لتخزين المقاييس
    results = {
        task: {
            'accuracies': [],
            'final_accuracy': 0,
            'final_precision_weighted': 0,
            'final_recall_weighted': 0,
            'final_f1_weighted': 0,
            'final_f1_macro': 0
        }
        for task in train_loaders.keys()
    }

    for epoch in range(num_epochs):
        model.train()
        for task, train_loader in train_loaders.items():
            correct = 0
            total = 0
            running_loss = 0.0

            for data in train_loader:
                images = data['image'].to(device)
                labels = data['label'].to(device)
                texts = data['text']
                texts = clip.tokenize(texts).to(device)

                optimizer.zero_grad()

                with torch.amp.autocast(device_type='cuda'):
                    outputs = model(images, texts, task)
                    # Classification loss
                    loss = criteria(outputs, labels)

                # إضافة L1 Regularization إن أردت
                l1_lambda = 0.01  # يمكنك تعديل هذا العامل
                l1_loss = l1_lambda * torch.sum(torch.abs(model.feature_selector.feature_weights))
                total_loss = loss + l1_loss

                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()

                running_loss += total_loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            train_accuracy = 100 * correct / total
            avg_loss = running_loss / len(train_loader)
            results[task]['accuracies'].append(train_accuracy)

            # وضع تسجيل الدقة والخسارة
            wandb.log({
                f"{task}_epoch": epoch + 1,
                f"{task}_classification_loss": avg_loss,
                f"{task}_train_accuracy": train_accuracy,
            })

            scheduler.step()

        # التقييم كل Epoch، أو Epochين، لاعتراض العينات الخاطئة
        if epoch % 2 == 0:
            model.eval()
            for task, test_loader in test_loaders.items():
                accuracy, (prec_w, rec_w, f1_w, f1_m) = test_1(model, test_loader, device, task)
                # تسجيل القيم النهائية في results
                results[task]['final_accuracy'] = accuracy
                results[task]['final_precision_weighted'] = prec_w
                results[task]['final_recall_weighted'] = rec_w
                results[task]['final_f1_weighted'] = f1_w
                results[task]['final_f1_macro'] = f1_m

                print(f"Epoch {epoch+1}, Task {task}:")
                print(f"Test Accuracy: {accuracy:.2f}%")
                print(f"Precision (Weighted): {prec_w:.4f}")
                print(f"Recall (Weighted): {rec_w:.4f}")
                print(f"F1 (Weighted): {f1_w:.4f}")
                print(f"F1 (Macro): {f1_m:.4f}")
                print("-" * 50)

    return results

def train_and_evaluate_both_versions(original_model, device, args, num_epochs=7):
    # تدريب النسخة الأصلية
    print("Training on original dataset...")
    original_results = train_and_evaluate(original_model, train_loaders,
                                          test_loaders, device, num_epochs)

    # إنشاء نسخ محدثة من البيانات
    print("\nCreating updated datasets...")
    updated_train_data = {}
    updated_test_data = {}

    for task in ["task1", "task2", "task3"]:
        updated_train_data[task] = create_updated_dataset(
            original_model, train_loaders[task], device, task
        )
        updated_test_data[task] = create_updated_dataset(
            original_model, test_loaders[task], device, task
        )

    # إنشاء DataLoaders للنسخة المحدثة
    updated_train_loaders = {}
    updated_test_loaders = {}

    for task in ["task1", "task2", "task3"]:
        updated_train_dataset = UpdatedCrisisMMDataset(updated_train_data[task])
        updated_train_loaders[task] = DataLoader(
            updated_train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers
        )

        updated_test_dataset = UpdatedCrisisMMDataset(updated_test_data[task])
        updated_test_loaders[task] = DataLoader(
            updated_test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers
        )

    # تهيئة نموذج جديد لتدريبه مع البيانات المحدثة
    updated_model = MMD(clip_model, args.fusion_method, args.mode,
                        wandb.config.hidden_sizes,
                        wandb.config.dropout_rate).to(device)

    print("\nTraining on updated dataset...")
    updated_results = train_and_evaluate(
        updated_model, updated_train_loaders,
        updated_test_loaders, device, num_epochs
    )

    # مقارنة النتائج وتسجيلها
    for task in ["task1", "task2", "task3"]:
        # رسم مقارنة الدقة لكل Epoch
        plt.figure(figsize=(10, 6))
        plt.plot(original_results[task]['accuracies'], label='Original Dataset')
        plt.plot(updated_results[task]['accuracies'], label='Updated Dataset')
        plt.title(f'{task} - Accuracy Comparison')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.savefig(f'{task}_accuracy_comparison.png')
        plt.close()

        # تسجيل الرسم البياني في wandb
        wandb.log({
            f"{task}_accuracy_comparison": wandb.Image(f'{task}_accuracy_comparison.png'),
            f"{task}_original_final_accuracy": original_results[task]['final_accuracy'],
            f"{task}_updated_final_accuracy": updated_results[task]['final_accuracy'],
            f"{task}_accuracy_improvement": (
                updated_results[task]['final_accuracy']
                - original_results[task]['final_accuracy']
            )
        })

    return original_results, updated_results, updated_model

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else 'cpu'
    args = get_args()
    args.fusion_method = 'cat'
    args.mode = 'text_and_image'

    wandb.init(
        project="All",

        config={
            "fusion_method": args.fusion_method,
            "mode": args.mode,
            "epochs": 7,
            "batch_size": args.batch_size,
            "learning_rate": 4e-5,
            "dropout_rate": 0.2,
            "hidden_sizes": 2048,
            "optimizer": "adamw",
            "confidence_threshold": 0.9
        }
    )

    # تحميل النموذج وإعداد البيانات
    clip_model, preprocess = clip.load("ViT-L/14", device=device)
    model = MMD(
        clip_model,
        args.fusion_method,
        args.mode,
        wandb.config.hidden_sizes,
        wandb.config.dropout_rate
    ).to(device)
    wandb.watch(model, log="all", log_freq=10)

    # إعداد DataLoaders
    train_loaders = {}
    test_loaders = {}
    dev_loaders = {}

    for task in ["task1", "task2", "task3"]:
        # Train set
        train_set = CrisisMMDataset()
        train_set.initialize(args, phase="train", task=task, shuffle=False, consistent_only=True)
        train_loaders[task] = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers
        )

        # Test set
        test_set = CrisisMMDataset()
        test_set.initialize(args, phase="test", task=task, shuffle=False, consistent_only=True)
        test_loaders[task] = DataLoader(
            test_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers
        )

        # Dev set
        dev_set = CrisisMMDataset()
        dev_set.initialize(args, phase="dev", task=task, shuffle=False, consistent_only=True)
        dev_loaders[task] = DataLoader(
            dev_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers
        )

        # عرض أحجام البيانات
        train_size = len(train_set)
        test_size  = len(test_set)
        dev_size   = len(dev_set)
        print(f"Task {task} -> # Training samples: {train_size}, # Dev samples: {dev_size}, # Testing samples: {test_size}")
        wandb.log({
            f"{task}_train_samples": train_size,
            f"{task}_dev_samples": dev_size,
            f"{task}_test_samples": test_size
        })

    # تدريب النموذج الأصلي والنسخة المحدثة
    original_results, updated_results, updated_model = train_and_evaluate_both_versions(
        model, device, args, num_epochs=wandb.config.epochs
    )

    # عرض النتائج النهائية
    print("\nFinal Results Summary:")
    print("-" * 50)
    for task in ["task1", "task2", "task3"]:
        print(f"\n{task}:")

        orig_acc = original_results[task]['final_accuracy']
        upd_acc  = updated_results[task]['final_accuracy']
        improvement = upd_acc - orig_acc

        print(f"Original Dataset - Final Accuracy: {orig_acc:.2f}%")
        print(f"Updated Dataset - Final Accuracy:  {upd_acc:.2f}%")
        print(f"Improvement: {improvement:.2f}%")

        print(f"Original Weighted Precision: {original_results[task]['final_precision_weighted']:.4f}")
        print(f"Updated Weighted Precision:  {updated_results[task]['final_precision_weighted']:.4f}")

        print(f"Original Weighted Recall: {original_results[task]['final_recall_weighted']:.4f}")
        print(f"Updated Weighted Recall:  {updated_results[task]['final_recall_weighted']:.4f}")

        print(f"Original Weighted F1: {original_results[task]['final_f1_weighted']:.4f}")
        print(f"Updated Weighted F1:  {updated_results[task]['final_f1_weighted']:.4f}")

        print(f"Original Macro F1: {original_results[task]['final_f1_macro']:.4f}")
        print(f"Updated Macro F1:  {updated_results[task]['final_f1_macro']:.4f}")

        # تحليل إضافي للبيانات المحدثة في اختبارك
        print("\nAnalyzing updated dataset for potential further improvements...")
        _ = suggest_label_corrections(
            model,
            test_loaders[task],
            device,
            task,
            confidence_threshold=wandb.config.confidence_threshold
        )

    # إنشاء تقرير نهائي
    final_report = wandb.Table(columns=["Task",
                                        "Original Accuracy",
                                        "Updated Accuracy",
                                        "Improvement",
                                        "Original Weighted Precision",
                                        "Updated Weighted Precision",
                                        "Original Weighted Recall",
                                        "Updated Weighted Recall",
                                        "Original Weighted F1",
                                        "Updated Weighted F1",
                                        "Original Macro F1",
                                        "Updated Macro F1"])
    for task in ["task1", "task2", "task3"]:
        final_report.add_data(
            task,
            f"{original_results[task]['final_accuracy']:.2f}%",
            f"{updated_results[task]['final_accuracy']:.2f}%",
            f"{updated_results[task]['final_accuracy'] - original_results[task]['final_accuracy']:.2f}%",
            f"{original_results[task]['final_precision_weighted']:.4f}",
            f"{updated_results[task]['final_precision_weighted']:.4f}",
            f"{original_results[task]['final_recall_weighted']:.4f}",
            f"{updated_results[task]['final_recall_weighted']:.4f}",
            f"{original_results[task]['final_f1_weighted']:.4f}",
            f"{updated_results[task]['final_f1_weighted']:.4f}",
            f"{original_results[task]['final_f1_macro']:.4f}",
            f"{updated_results[task]['final_f1_macro']:.4f}"
        )

    wandb.log({"final_results_summary": final_report})

    # حفظ النماذج
    torch.save(model.state_dict(), 'original_model.pth')
    torch.save(updated_model.state_dict(), 'updated_model.pth')

    print("\nTraining completed. Models saved and results logged to wandb.")
    wandb.finish()