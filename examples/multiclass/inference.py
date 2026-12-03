import math
import logging
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict
from devtools import debug

import argparse

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from pydantic import BaseModel
import pandas as pd

from fairseq.models.roberta import RobertaModel, RobertaHubInterface
from class_service.model import Multiclass, MulticlassConfig



def get_roberta(model_dir, model_name, bpe_dir):
    bpe_dir = Path(bpe_dir)
    encoder_json = str(bpe_dir/"encoder.json")
    vocab_bpe = str(bpe_dir/"vocab.bpe")
    roberta = RobertaModel.from_pretrained(model_dir, checkpoint_file=model_name, gpt2_encoder_json=encoder_json, gpt2_vocab_bpe=vocab_bpe)
    roberta.eval()
    return roberta
        

def reverse_label_map(codes: List[str], reversed_map: Dict[str, int]) -> torch.Tensor:
    codes_idx = []
    for c in codes:
        while True:
            if c in reversed_map:
                codes_idx.append(reversed_map[c])
            if '--' in c:
                c = c[:c.rfind('--')]
            else:
                break

    t = F.one_hot(torch.tensor(codes_idx, dtype=int), num_classes=len(reversed_map)).sum(dim=0)
    t[t>0] = 1
    return t


def get_level_mask(reversed_map: Dict[str, int], level) -> torch.Tensor:
    if level == 0:
        return torch.ones(len(reversed_map))
    level_idx = []
    for code, idx in reversed_map.items():
        if len(code.split('--')) == level:
            level_idx.append(idx)
    return F.one_hot(torch.tensor(level_idx, dtype=int), num_classes=len(reversed_map)).sum(dim=0)

def compute_f1_str(preds,labels, level = 1, label_set = []):
    tp, fp, fn = 0, 0, 0
    for p, l in zip(preds, labels):
        p.replace('0', '_')
        l.replace('0', '_')
        try:
            p = eval(p)
        except:
            p = p.split()
        try:
            l = eval(l)
        except:
            l = l.split()
        p_set = set()
        l_set = set()
        for pred in p:
            p_list = pred.split('--')
            if len(p_list) >= level:
                to_add_pred = '--'.join(p_list[:level])
                if not label_set or to_add_pred in label_set:
                    p_set.add(to_add_pred)
        for label in l:
            l_list = label.split('--')
            if len(l_list) >= level:
                to_add_label = '--'.join(p_list[:level])
                if not label_set or to_add_label in label_set:
                    l_set.add('--'.join(l_list[:level]))
        tp += len(p_set & l_set)
        fp += len(p_set - l_set)
        fn += len(l_set - p_set)
    
    prec = tp/(tp+fp)
    recall = tp/(tp+fn)
    f1 = 2*prec*recall/(prec+recall)

    return {"precision": prec, "recall": recall, "f1": f1}

        

def compute_f1(preds_file, label_file, reversed_map):
    pred_code_idx = []
    target_code_idx = []
    with open(preds_file) as f:
        for l in f:
            pred_code_idx.append(reverse_label_map(l.strip().split(), reversed_map))
    with open(label_file) as f:
        for l in f:
            target_code_idx.append(reverse_label_map(l.strip().split(), reversed_map))
            

    assert len(target_code_idx) == len(pred_code_idx), f"{len(target_code_idx)} != {len(pred_code_idx)}"
    pred_code_idx[0] = torch.nn.ConstantPad1d((0, len(reversed_map) - pred_code_idx[0].shape[0]), 0)(pred_code_idx[0])
    pred_code_idx = pad_sequence(pred_code_idx, batch_first=True)

    target_code_idx[0] = torch.nn.ConstantPad1d((0, len(reversed_map) - target_code_idx[0].shape[0]), 0)(target_code_idx[0])
    target_code_idx = pad_sequence(target_code_idx, batch_first=True)

    for level in range(4):
        level_mask = get_level_mask(reversed_map, level)
        masked_preds = level_mask * pred_code_idx
        masked_targets = level_mask * target_code_idx

        tp = (masked_preds * masked_targets).sum()
        fp = (masked_preds * (1-masked_targets)).sum()
        fn = ((1-masked_preds)*masked_targets).sum()
        precision = tp/(tp+fp)
        recall = tp/(tp+fn)
        f1 = precision*recall*2/(precision+recall+1e-20)
        print(f"====level {level} | {level_mask.sum().item()} classes ====")
        print(f"tp:        {tp}")
        print(f"fp:        {fp}")
        print(f"fn:        {fn}")
        print(f"precision  {precision}")
        print(f"recall     {recall}")


        print(f"f1         {f1}")



    

def inference_batch(transcripts_file, model, output_dir, set_type, batch_size=1):
    print(f"Run batch inference on {transcripts_file}, batch size: {batch_size}") 
    transcripts = []
    with open(transcripts_file) as f:
        for l in f:
            transcripts.append(l.strip())
    
    pred_code_idx = []
    all_probs = []
    all_codes = []
    
    def gen_batch(transcripts, batch_size):
        
        batch = []
        for idx, t in enumerate(transcripts):
            batch.append(t)
            if (idx + 1) % batch_size == 0:
                yield batch
                batch = []
        if batch:
            yield batch
    for trans in tqdm(gen_batch(transcripts, batch_size), total=math.ceil(len(transcripts)/batch_size)):
        tokens = model.encode(trans)
        assert len(tokens) < model.max_positions
        probs = model.inference(tokens)
        all_probs.append(probs)
        call_codes_list = model.decode(probs)
        
        all_codes.extend(call_codes_list)
        for call_codes in call_codes_list:
            pred_code_idx.append(reverse_label_map(call_codes, model.label2id))

    label_seq = [model.id2label[idx] for idx in range(len(model.id2label))]
    all_probs = torch.cat(all_probs, 0)
    torch.save(all_probs, Path(output_dir) / f"{set_type}.predict_probs.pt") 
    all_prob_df = pd.DataFrame(all_probs, columns=label_seq)
    all_prob_df.to_csv(Path(output_dir)/f"{set_type}.predict_probs.csv", index=False)

    with open(Path(output_dir) / f"{set_type}.predict_labels.txt", "w") as f:
        for l in all_codes:
            f.write(' '.join(l) + "\n")

        
   # for idx, c in enumerate(pred_code_idx[0]):
   #     if c == 1:
   #         print([k for k, v in model.label2id.items() if v == idx])
   # for idx, c in enumerate(target_code_idx[0]):
   #     if c == 1:
   #         print([k for k, v in model.label2id.items() if v ==idx])

    

def get_parser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--model-dir",
        "-d",
        required=True,
        type=str,
        help="model directory, contains model, input text, output labels")
    parser.add_argument(
        "--version",
        "-v",
        required=True,
        type=str,
        help="dataset version")
    parser.add_argument(
        "--split",
        "-s",
        required=False,
        type=str,
        default="all",
        help="test data split to run inference/benchmark on")
    parser.add_argument(
        "--model-version",
        "-m",
        required=False,
        type=str,
        default="",
        help="Model version to look for inside the model dir, default to version specified in config")
    parser.add_argument(
        "--model-name",
        "-n",
        required=False,
        type=str,
        default="",
        help="Model name to look for inside the zip file(model_version.zip), default to model name specified in config")
    parser.add_argument(
        "--batch",
        "-b",
        required=False,
        type=int,
        default=1,
        help="batch size to feed into the model")
    parser.add_argument(
        "--data-type",
        "-t",
        required=False,
        type=str,
        default="transcripts",
        help="summaries/transcripts")
    parser.add_argument(
        "--infer",
        "-i",
        action="store_true",
        required=False,
        help="run inference with inputs")
    return parser


if __name__ == "__main__":
    FORMAT="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s"
    logging.basicConfig(level=logging.INFO, format=FORMAT)
    parser = get_parser()
    args = parser.parse_args()
    
    set_types = ["test", "valid"] if args.split == 'all' else [ args.split ]
    version = args.version
    data_type = args.data_type
    #label_dict = "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/v3-lv3-summ-bin/label/dict.txt"
    #model_dir = "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/v3-lv3-summ-bin/"
    model_dir = Path(args.model_dir) 
    config = MulticlassConfig()
    if args.model_version:
        config.model_version = args.model_version
    if args.model_name:
        config.model_name = args.model_name
    debug(config)    
    
    model = Multiclass.from_pretrained(model_dir, config)


    output_dir = model_dir / "benchmark"
    output_dir.mkdir(exist_ok=True, parents=True)
    # run inference on transcripts
    for set_type in set_types:
    
        label_file = Path(model_dir) /  f"{set_type}.{version}.label"
        transcripts_file = Path(model_dir) / f"{set_type}.{version}.{data_type}.raw"
        if args.infer:
            inference_batch(transcripts_file, model, output_dir, set_type, batch_size=args.batch)
    
        # compute f1 on the outputs of inference file
        compute_f1(output_dir / f"{set_type}.predict_labels.txt", label_file, model.label2id)
    



