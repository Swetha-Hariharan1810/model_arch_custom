import argparse
import torch
from pathlib import Path
from fairseq.models.roberta.model import RobertaWrapper
from zipfile import ZipFile 
from .inference import get_roberta


def get_parser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--model-dir",
        "-d",
        type=str,
        required=True,
        help="model directory, which must have a sub-directory(label) contains label dict")
    parser.add_argument(
        "--model-name",
        "-m",
        type=str,
        required=True,
        help="model name")
    parser.add_argument(
        "--model-version",
        "-v",
        type=str,
        required=True,
        help="model version/archive name")
    parser.add_argument(
        "--bpe-dir",
        "-b",
        type=str,
        required=False,
        default="/home/ubuntu/codebase/data/other/gpt2_bpe/")
    return parser

def main(model_dir, model_name, bpe_dir):
    model_dir = Path(model_dir)
    roberta = get_roberta(model_dir, f"{model_name}.pt", bpe_dir) 
    roberta.eval()
    with torch.no_grad():
        roberta_wrapper = RobertaWrapper(roberta.model)
        tokens = torch.LongTensor([[ 0, 38741, 21, 829, 31, 10, 2240, 4, 2]])
        logits = roberta.model(src_tokens=tokens, features_only=True, classification_head_name='sentence_classification_head')
        

        traced_model = torch.jit.trace(roberta_wrapper, (tokens), strict=False)

        check_input = torch.randint(40000, (5, 20))
        eager_logits, _ = roberta.model(src_tokens=check_input, features_only=True, classification_head_name='sentence_classification_head')
        jit_logits = traced_model(check_input)
        assert torch.allclose(eager_logits, jit_logits)
    
    jit_model_name = f"{model_name}.jit.pt"
    traced_model.save(model_dir / jit_model_name)
    print("create ZIP archive")
    z = ZipFile(model_dir/f"{args.model_version}.zip", 'w')
    z.write(Path(bpe_dir)/"encoder.json", "bpe/encoder.json")
    z.write(Path(bpe_dir)/"vocab.bpe", "bpe/vocab.bpe")
    z.write(model_dir/"input0"/"dict.txt", "input0/dict.txt")
    z.write(model_dir/"label"/"dict.txt", "label/dict.txt")
    z.write(model_dir/jit_model_name, jit_model_name)

   

    

if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    main(args.model_dir, args.model_name, args.bpe_dir)

