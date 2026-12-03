#!/usr/bin/bash
DATA_BIN=$1
V=$2
DATA_TYPE=$3
for SPLIT in train valid #test
do
python -m examples.roberta.multiprocessing_bpe_encoder \
--encoder-json /home/ubuntu/codebase/data/other/gpt2_bpe/encoder.json \
--vocab-bpe /home/ubuntu/codebase/data/other/gpt2_bpe/vocab.bpe \
--inputs "$DATA_BIN/$SPLIT.$V.$DATA_TYPE.raw" \
--outputs "$DATA_BIN/$SPLIT.$V.$DATA_TYPE" \
--workers 60 \
--keep-empty
done

rm -fr $DATA_BIN/input0
rm -fr $DATA_BIN/label
mkdir $DATA_BIN/input0
mkdir $DATA_BIN/label
fairseq-preprocess \
--only-source \
--trainpref "$DATA_BIN/train.$V.$DATA_TYPE" \
--validpref "$DATA_BIN/valid.$V.$DATA_TYPE" \
--destdir "$DATA_BIN/input0" \
--workers 60 \
--srcdict /home/ubuntu/codebase/data/other/gpt2_bpe/dict.txt

fairseq-preprocess \
--only-source \
--trainpref "$DATA_BIN/train.$V.label" \
--validpref "$DATA_BIN/valid.$V.label" \
--destdir "$DATA_BIN/label" \
--workers 60 \
--srcdict "$DATA_BIN/labeldict.txt"
