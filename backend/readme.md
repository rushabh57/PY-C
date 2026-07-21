# try fronted 
node install
npm run dev

# for backend
pip install -r Requirements.txt

# train model
python train.py --csv metadata.csv --images ./ds/tiny_dataset --epochs 15 --batch_size 16 --freeze_epochs 5

# run build_metadata.py file
python build_metadata.py --root ./ds/tiny_dataset 
--out metadata.csv --val_split 0.2
--------------
--epochs 15 = total training passes over your dataset, split across two phases (Phase 1 + Phase 2 = 15 total).
--freeze_epochs 5 = how many of those 15 epochs are Phase 1 (backbone frozen, only training the new classification head). The remaining 15 - 5 = 10 epochs are Phase 2 (backbone unfrozen, fine-tuning the whole network).


Epochs 1-5: only the last layer trains (fast — most of the network is frozen, so fewer computations and gradients).
Epochs 6-15: the entire EfficientNet-B0 network trains (slower per epoch — full backward pass through all layers).

---------------


python train.py --csv metadata.csv --images ./ds/tiny_dataset --epochs 15 --batch_size 16 --freeze_epochs 5
[TRAIN] device=cpu
[TRAIN] num_classes=10 train=316 val=78
[HEAD 1/5] train_loss=2.2312 train_acc=0.1899 val_loss=2.1177 val_acc=0.2949
[HEAD 2/5] train_loss=1.9468 train_acc=0.3671 val_loss=1.9116 val_acc=0.4231
[HEAD 3/5] train_loss=1.7655 train_acc=0.4905 val_loss=1.7864 val_acc=0.4872
[HEAD 4/5] train_loss=1.6046 train_acc=0.5728 val_loss=1.6990 val_acc=0.5256
[HEAD 5/5] train_loss=1.5050 train_acc=0.5949 val_loss=1.6054 val_acc=0.5256
[FT 1/10] train_loss=1.3786 train_acc=0.6487 val_loss=1.4996 val_acc=0.5513
[FT 2/10] train_loss=1.1233 train_acc=0.7563 val_loss=1.3742 val_acc=0.5513
[FT 3/10] train_loss=0.9776 train_acc=0.7753 val_loss=1.2818 val_acc=0.5641
[FT 4/10] train_loss=0.8150 train_acc=0.8418 val_loss=1.2146 val_acc=0.6282
[FT 5/10] train_loss=0.6562 train_acc=0.8924 val_loss=1.1480 val_acc=0.6154
[FT 6/10] train_loss=0.5942 train_acc=0.8639 val_loss=1.0945 val_acc=0.6410
[FT 7/10] train_loss=0.4733 train_acc=0.9114 val_loss=1.0782 val_acc=0.6410
[FT 8/10] train_loss=0.4282 train_acc=0.8956 val_loss=1.0686 val_acc=0.6410
[FT 9/10] train_loss=0.3394 train_acc=0.9525 val_loss=1.0579 val_acc=0.6538
[FT 10/10] train_loss=0.2939 train_acc=0.9684 val_loss=1.0531 val_acc=0.6667
[TRAIN] done. best_val_acc=0.6667 saved to checkpoint.pt

# check via: Get-Content checkpoint.pt.labels.json 
What this means for your 0.70 confidence threshold: with 67% raw accuracy, most single-photo predictions won't clear 0.70 confidence — which is actually fine, that's exactly the fallback path your fusion design exists for. Just don't be surprised if the app asks for a second photo often right now.