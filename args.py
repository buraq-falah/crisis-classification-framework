import argparse

def get_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--mode", choices=["both", "image_only", "text_only"])
    parser.add_argument("--task", choices=["task1", "task2", "task2_merged"])
    parser.add_argument("--learning_rate", default=2e-3, type=float)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--save_dir",default='', type=str)
    parser.add_argument("--model_name", default="", type=str)
    parser.add_argument("--data_root", default="/home/buraq/clip_test/DD", type=str)
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--custom_data_root', type=str, default='/home/buraq/clip_test',
                    help='Path to the custom multimodal dataset (images + text)')

    # data processing
    parser.add_argument("--load_size", default=228, type=int)
    parser.add_argument("--crop_size", default=224, type=int)
    parser.add_argument('--max_dataset_size', default=2147483648, type=int)
    return parser.parse_args()

