import os
import csv
import torch
import argparse

import numpy as np
from config import cfg
from model import make_model
from utils.logger import setup_logger
from utils.re_ranking import re_ranking
from data.build_DG_dataloader import build_reid_test_loader
from processor.ori_vit_processor_with_amp import do_inference as do_inf
from processor.part_attention_vit_processor import do_inference as do_inf_pat

#Added
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity
import cv2
from sklearn.preprocessing import minmax_scale
import random

num_matches = 200
def set_seed(seed=1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(1234)

#from torch.backends import cudnn

def extract_feature(model, dataloaders, num_query):
    features = []
    count = 0
    # -------- Added --------
    img_paths = []

    for data in dataloaders:
        
        # ---- ADDED imagepath -------
        img, a, b, imgpath, _ = data.values()
        #obtain values form dict data
        n, c, h, w = img.size()
        count += n
        ff = torch.FloatTensor(n, 768).zero_().cuda()  # 2048 is pool5 of resnet
        # AddedLast
        # ff = torch.FloatTensor(n, 1024).zero_().cuda()  # 2048 is pool5 of resnet
        
        for i in range(2):
            input_img = img.cuda()
            outputs = model(input_img)
            f = outputs.float()
            ff = ff + f
        fnorm = torch.norm(ff, p=2, dim=1, keepdim=True)
        ff = ff.div(fnorm.expand_as(ff))
        features.append(ff)
        # ------ Added -----------
        img_paths.extend(imgpath) 
        
    features = torch.cat(features, 0)
    
    qf = features[:num_query]
    gf = features[num_query:]

    # ---- Addded 
    query_paths = img_paths[:num_query]
    gallery_paths = img_paths[num_query:]
    
    return qf, gf, query_paths, gallery_paths



# --- Added ----  Predict class labels
def predict_classes(img_paths, classifier, transform):
    preds = []
    for path in img_paths:
        img = Image.open(path).convert('RGB')
        img = transform(img).unsqueeze(0).cuda()
        with torch.no_grad():
            pred = classifier(img)
            pred_label = pred.argmax(dim=1).item()
        preds.append(pred_label)
    return preds

# --- Added2 ----  
def get_soft_predictions(img_paths, classifier):
    probs = []
    for path in img_paths:
        img = Image.open(path).convert('RGB')
        img = transform(img).unsqueeze(0).cuda()
        with torch.no_grad():
            output = classifier(img)
            prob = F.softmax(output, dim=1)  # get probabilities
            probs.append(prob.squeeze(0))  # shape: (num_classes,)
    return torch.stack(probs)  # shape: (num_images, num_classes)
def normalize_distances(re_rank_dist):
    norm_dist = np.zeros_like(re_rank_dist)
    for i in range(re_rank_dist.shape[0]):
        norm_dist[i] = minmax_scale(re_rank_dist[i])
    return norm_dist

def compute_adjusted_distances(norm_re_rank, query_probs, gallery_probs, alpha, threshold=0.8):
    num_queries, num_gallery = norm_re_rank.shape
    adjusted_dist = np.zeros_like(norm_re_rank)

    for i in range(num_queries):
        query_prob = query_probs[i]
        query_class = torch.argmax(query_prob).item()
        top_prob = query_prob[query_class].item()
        
        thresh_query_prob = 0.8   
        if top_prob >= thresh_query_prob: 
            for j in range(gf.shape[0]):  # For each gallery
                prob_on_query_class = gallery_probs[j][query_class].item()
        
                clipped_prob = min(prob_on_query_class, 0.99)
                adjusted_dist[i, j] = norm_re_rank[i, j] * (1 - clipped_prob)
                
                # penalty = 1 - prob_on_query_class
                # adjusted_dist[i, j] = alpha * norm_re_rank[i, j] + (1 - alpha) * penalty
        else: 
            adjusted_dist[i, :] =  norm_re_rank[i, :]

        
    return adjusted_dist

def write_txt_file(indices, query_classes, gallery_classes, path, query_probs):
    
    # # without Hard classifier
    # m, n = indices.shape
    # with open(args.track, 'wb') as f_w:
    #     for i in range(m):
    #         write_line = indices[i][:100] + 1
    #         write_line = ' '.join(map(str, write_line.tolist())) + '\n'
    #         f_w.write(write_line.encode())

    # Hard classifier
    thresh_query_prob = 0.9
    with open(path, 'wb') as f_w:
        for i in range(indices.shape[0]):
            query_prob = query_probs[i]
            query_class = query_classes[i]
            top_prob = query_prob[query_class].item()
            
            if top_prob >= thresh_query_prob:
                query_class = query_classes[i]
                filtered_indices = []
                for idx in indices[i]:
                    if gallery_classes[idx] == query_class:
                        filtered_indices.append(idx)
                    if len(filtered_indices) == 100:
                        break
                if len(filtered_indices) < 100:
                    filtered_indices += list(indices[i][:100 - len(filtered_indices)])
                
                write_line = np.array(filtered_indices) + 1
                write_line = ' '.join(map(str, write_line.tolist())) + '\n'
                f_w.write(write_line.encode())

            else:
                write_line = indices[i][:100] + 1
                write_line = ' '.join(map(str, write_line.tolist())) + '\n'
                f_w.write(write_line.encode())
                    
            
def run_all_alphas(
    re_rank_dist,
    query_probs,
    gallery_probs,
    query_classes,
    gallery_classes,
    base_track_path,
    alpha_values=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
):
    # norm_re_rank = normalize_distances(re_rank_dist)
    norm_re_rank = re_rank_dist

    for alpha in alpha_values:
        print(f"\nRunning for alpha = {alpha}")
        adjusted_dist = compute_adjusted_distances(
            norm_re_rank, query_probs, gallery_probs, alpha
        )

        indices = np.argsort(adjusted_dist, axis=1)[:, :num_matches]

        alpha_str = f"{int(alpha * 100)}"
        txt_filename = f"{base_track_path}_alpha{alpha_str}.txt"
        write_txt_file(indices, query_classes, gallery_classes, txt_filename, query_probs)
       
        print(f"Saved: {txt_filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReID Training")
    parser.add_argument(
        "--config_file", default="./config/PAT.yml", help="path to config file", type=str
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    parser.add_argument(
        "--track", default="./config/PAT.yml", help="path to config file", type=str
    )
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    output_dir = os.path.join(cfg.LOG_ROOT, cfg.LOG_NAME)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("PAT", output_dir, if_train=False)
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID

    model = make_model(cfg, cfg.MODEL.NAME, 0,0,0)
    model.load_param(cfg.TEST.WEIGHT)
    
    # --- Added  ---
    num_classes = 3
    classifier = models.resnet18()
    classifier.fc = nn.Linear(classifier.fc.in_features, num_classes)
    classifier.load_state_dict(torch.load('classification/image_classifier.pth'))
    classifier = classifier.cuda()
    classifier.eval()
    
    # ---- Added ------ Transform for classifier
    transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
    ])


    for testname in cfg.DATASETS.TEST:
        val_loader, num_query = build_reid_test_loader(cfg, testname)
        if cfg.MODEL.NAME == 'part_attention_vit':
            do_inf_pat(cfg, model, val_loader, num_query)
        else:
            do_inf(cfg, model, val_loader, num_query)
    with torch.no_grad():
        # ----- Added ----- query_paths, gallery_paths 
        qf, gf, query_paths, gallery_paths = extract_feature(model, val_loader, num_query)

    # save feature
    qf=qf.cpu().numpy()
    gf=gf.cpu().numpy()
    np.save("./qf.npy", qf)
    np.save("./gf.npy", gf)

    q_g_dist = np.dot(qf, np.transpose(gf))
    q_q_dist = np.dot(qf, np.transpose(qf))
    g_g_dist = np.dot(gf, np.transpose(gf))
    
    # Re-ranking improves the original ranking by considering relationships among query and gallery samples.
    re_rank_dist = re_ranking(q_g_dist, q_q_dist, g_g_dist)
    
    #  --- Added2 ---- 
    query_probs = get_soft_predictions(query_paths, classifier)  # (num_query, num_classes)
    gallery_probs = get_soft_predictions(gallery_paths, classifier)  # (num_gallery, num_classes)
    print("\n\n------------------")
    print(len(gallery_probs))
    print(len(gallery_probs[0]))
    print(gf.shape)
    
    # ---- Added2 ------- adjust the distances using (1-prob) * (distance) idea
    alpha = 0.7
    # norm_re_rank = normalize_distances(re_rank_dist)
    # norm_re_rank = re_rank_dist
    # adjusted_dist = compute_adjusted_distances(norm_re_rank, query_probs, gallery_probs, alpha)
    adjusted_dist = re_rank_dist
    
    # argsort picks top 100 best matches for every query based on adjusted distance.
    #  ------ Added 2 ------ change argsort input
    indices = np.argsort(adjusted_dist, axis=1)[:, :num_matches]
    # indices = np.argsort(re_rank_dist, axis=1)[:, :num_matches]
    
    # ---- Added ------ Predict classes ---
    query_classes = predict_classes(query_paths, classifier, transform)
    gallery_classes = predict_classes(gallery_paths, classifier, transform)
    
    # --- Added2 ---- try different alphas
    # run_all_alphas(
    #     re_rank_dist=re_rank_dist,
    #     query_probs=query_probs,
    #     gallery_probs=gallery_probs,
    #     query_classes=query_classes,
    #     gallery_classes=gallery_classes,
    #     base_track_path=args.track.split(".txt")[0],  # No extension
    #     alpha_values=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    # )
    
    
    
    
    # ----- Added2 ---- to check Classifier-adjusted distances    
    save_dir ="check"
    os.makedirs(save_dir, exist_ok=True)
    top_k = 10  # how many top matches to save
    query_idx = 32  # only process the first query

    query_class = query_classes[query_idx]
    query_image = cv2.imread(query_paths[query_idx])
    query_image = cv2.resize(query_image, (128, 256))

    query_prob = query_probs[query_idx]  # (num_classes,)
    query_class2 = torch.argmax(query_prob).item()  # Top-1 class of query
    top_prob = query_prob[query_class].item()
    print("\n\nquery_class", query_class, query_class2)
    print("query_prob", query_prob)
    print("top_prob", top_prob)
    print("query path: ", query_paths[query_idx])
    # --- Collect BEFORE images ---
    row_before = [query_image]
    print("\n--- BEFORE adjustment ---")
    top_indices_before = np.argsort(re_rank_dist[query_idx])[:top_k]
    for rank, gallery_idx in enumerate(top_indices_before):
        gallery_path = gallery_paths[gallery_idx]
        prob = gallery_probs[gallery_idx][query_class].item()
        dist = re_rank_dist[query_idx][gallery_idx].item()
        print(f"Rank {rank+1}: {os.path.basename(gallery_path)} | Prob: {prob:.2f}, Dist: {dist:.4f}")

        img = cv2.imread(gallery_path)
        img = cv2.resize(img, (128, 256))
        row_before.append(img)

    # --- Collect AFTER images ---
    row_after = [query_image]
    print("\n--- AFTER adjustment ---")
    top_indices_after = np.argsort(adjusted_dist[query_idx])[:top_k]
    for rank, gallery_idx in enumerate(top_indices_after):
        gallery_path = gallery_paths[gallery_idx]
        prob = gallery_probs[gallery_idx][query_class].item()
        dist = adjusted_dist[query_idx][gallery_idx].item()
        dist_before = re_rank_dist[query_idx][gallery_idx].item()
        print(f"Rank {rank+1}: {os.path.basename(gallery_path)} | Prob: {prob:.2f}, AdjDist: {dist:.4f}, Dist_Before: {dist_before:.4f}")

        img = cv2.imread(gallery_path)
        img = cv2.resize(img, (128, 256))
        row_after.append(img)

    # --- Stack rows and save final image ---
    combined_image = np.vstack([
        np.hstack(row_before),
        np.hstack(row_after)
    ])
    output_path = os.path.join(save_dir, "comparison_2.jpg")
    cv2.imwrite(output_path, combined_image)
    print(f"\nSaved combined image to {output_path}")


    
    # --- Added ---- Filter retrievals ---
    # m = num_queries, n = num galleries matched
    write_txt_file(indices, query_classes, gallery_classes, args.track, query_probs)
    
    # ---- Added --- Comment the code below
    # m, n = indices.shape
    # # # print('m: {}  n: {}'.format(m, n))
    # with open(args.track, 'wb') as f_w:
    #     for i in range(m):
    #         write_line = indices[i] + 1
    #         write_line = ' '.join(map(str, write_line.tolist())) + '\n'
    #         f_w.write(write_line.encode())

    lista_nombres = ["{:06d}.jpg".format(i) for i in range(1, len(indices) + 1)]
    output_path = args.track.split(".txt")[0] + "_submission.csv"

    with open(output_path, 'w', newline='') as archivo_csv:
        csv_writter = csv.writer(archivo_csv)
        csv_writter.writerow(['imageName', 'Corresponding Indexes'])
        for numero, track in zip(lista_nombres, indices):
            track_str = ' '.join(map(str, track + 1))
            csv_writter.writerow([numero, track_str])
