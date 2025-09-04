from sklearn.utils.class_weight import compute_class_weight
from args import *
from crisismmd_dataset import *
from tqdm import tqdm
from torch.utils.data import DataLoader
import numpy
opt = get_args()
train_set = CrisisMMDataset()
train_set.initialize(opt, phase="train", task="task2_merged", shuffle=False, consistent_only=True)
train_loader = DataLoader(train_set, batch_size=opt.batch_size, shuffle=True, num_workers=opt.num_workers)
label_all = []
for data in tqdm(train_loader):
    labels = list(data['label'].numpy())
    label_all = label_all+labels
class_wts = compute_class_weight(class_weight='balanced', classes=np.unique(label_all), y=label_all)

# convert class weights to tensor
weights= torch.tensor(class_wts,dtype=torch.float)
weights = weights.to(device)

print("weight = ", class_wts)