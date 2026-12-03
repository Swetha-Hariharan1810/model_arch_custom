import argparse
import json
import re
import os
from fairseq.data.encoders.gpt2_bpe import get_encoder

def main(args):
    bpe = get_encoder(os.path.join(args.bpe_path, "encoder.json"), os.path.join(args.bpe_path, "vocab.bpe"))
    fout = open(args.output, 'w')
    with open (args.input, 'r') as f:
        for line in f:
            sent = line.strip()
            bpe_sents = bpe.decode([int(t) for t in sent.split(' ')]).replace('\n', ' ')
            fout.write(bpe_sents+"\n")
        

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='preprocess pubmed data')
    parser.add_argument("--input", type=str, help='input data folder')
    parser.add_argument("--output", type=str, help='output data folder')
    parser.add_argument("--bpe-path", type=str, help='gpt2 bpe data folder')
    args = parser.parse_args()
    main(args)
