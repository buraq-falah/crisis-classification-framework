import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from base_dataset import BaseDataset
from process import clean_text
import clip
import warnings
from args import get_args

warnings.filterwarnings('ignore')

# text_processor = TextProcessor()
task_dict = {
  "task1": "informative",
  "task2": "humanitarian",
  "task2_merged": "humanitarian",
  "task3": 'damage'
}

labels_task1 = {
  "informative": 1,
  "not_informative": 0
}

labels_task2 = {
  "infrastructure_and_utility_damage": 0,
  "not_humanitarian": 1,
  "other_relevant_information": 2,
  "rescue_volunteering_or_donation_effort": 3,
  "vehicle_damage": 4,
  "affected_individuals": 5,
  "injured_or_dead_people": 6,
  "missing_or_found_people": 7,
}

labels_task3 = {
  "little_or_no_damage": 0,
  "mild_damage": 1,
  "severe_damage": 2,
}

labels_task2_merged = {
  'infrastructure_and_utility_damage': 0,
  'vehicle_damage': 0,
  'rescue_volunteering_or_donation_effort': 1,
  'not_humanitarian': 2,
  'affected_individuals': 3,
  'injured_or_dead_people': 3,
  'missing_or_found_people': 3,
  'other_relevant_information': 4,
}

class CrisisMMDataset(BaseDataset):
  def read_data(self, ann_file, phase):
      with open(ann_file, encoding="utf-8") as f:
          self.info = f.readlines()[1:]

      self.data_list = []

      for l in self.info:
          l = l.rsplit("\n")
          event_name, tweet_id, image_id, tweet_text, image, label, label_text, label_image, label_text_image = l[0].split("\t")
          image_path = f"{self.dataset_root}/{image}"
          if self.consistent_only and self.label_map[label_text] != self.label_map[label_image]:
              continue

          self.data_list.append(
              {
                  "path_image": image_path,
                  "text": clean_text(tweet_text),
                  "text_tokens": clip.tokenize(clean_text(tweet_text)),
                  "label_str": label,
                  "label": self.label_map[label],
                  "label_image_str": label_image,
                  "label_image": self.label_map[label_image],
                  "label_text_str": label_text,
                  "label_text": self.label_map[label_text],
                  "image_id": image_id,
                  "text_id": tweet_id
              }
          )

  def read_data_task3(self, ann_file):
      with open(ann_file, encoding="utf-8") as f:
          self.info = f.readlines()[1:]

      self.data_list = []

      for l in self.info:
          l = l.rsplit("\n")
          event_name, tweet_id, image_id, tweet_text, image, label = l[0].split("\t")
          self.data_list.append(
              {
                  "path_image": f'{self.dataset_root}/{image}',
                  "text": clean_text(tweet_text),
                  "text_tokens": clip.tokenize(clean_text(tweet_text)),
                  "label_str": label,
                  "label": self.label_map[label],
                  "image_id": image_id,
                  "text_id": tweet_id
              }
          )

  def initialize(self, opt, phase="train", task="task2", shuffle=False, consistent_only=True):
      self.opt = opt
      self.shuffle = shuffle
      self.consistent_only = consistent_only
      self.dataset_root = f"{self.opt.custom_data_root}/CrisisMMD_v2.0"
      self.label_map = None
      if task == "task1":
          self.label_map = labels_task1
      elif task == "task2":
          self.label_map = labels_task2
      elif task == 'task2_merged':
          self.label_map = labels_task2_merged
      elif task == "task3":
          self.label_map = labels_task3
      ann_file = f"{self.dataset_root}/crisismmd_datasplit_all/task_{task_dict[task]}_text_img_{phase}.tsv"
      if task == 'task3':
          self.read_data_task3(ann_file)
      else:
          self.read_data(ann_file, phase)

      if self.shuffle:
          np.random.default_rng(seed=0).shuffle(self.data_list)
      self.data_list = self.data_list[:self.opt.max_dataset_size]

      # Load CLIP model and preprocessing
      self.clip_model, self.preprocess = clip.load("ViT-L/14", device="cpu")

  def __getitem__(self, index):
      data = self.data_list[index]
      to_return = {k: v for k, v in data.items()}
      with Image.open(data["path_image"]).convert("RGB") as img:
          image = self.preprocess(img)  # Use CLIP's preprocess
      to_return["image"] = image
      return to_return

  def __len__(self):
      return len(self.data_list)

  def name(self):
      return "CrisisMMDataset"

if __name__ == "__main__":
  device = "cuda" if torch.cuda.is_available() else "cpu"
  opt = get_args()
  train_set = CrisisMMDataset()
  train_set.initialize(opt, phase="train", task="task2", shuffle=False, consistent_only=True)
  train_loader = DataLoader(train_set, batch_size=opt.batch_size, shuffle=True, num_workers=opt.num_workers)
  for data in tqdm(train_loader, total=len(train_loader)):
      x = (data['image'].to(device), data['text_tokens'].to(device))
      y = data['label'].to(device)
      print(x[1].shape, data["text"])
