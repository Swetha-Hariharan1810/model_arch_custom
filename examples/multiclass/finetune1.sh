DATA_BIN=$1
PT_SAVE_DIR=/tmp/tmptrain
NUM_CLASSES=$2

mkdir -p $PT_SAVE_DIR
python /home/ubuntu/codebase/model_arch_custom/fairseq_cli/train.py $DATA_BIN \
--restore-file /home/ubuntu/codebase/data/MDT_summary_mappings/classification/v3-lv1-bin/v3-lv1.ft1.ckpt_best.pt \
--save-dir $PT_SAVE_DIR \
--max-positions 5500 \
--max-sentences 32 \
--max-tokens 8192 \
--update-freq 2 \
--task sentence_prediction \
--reset-optimizer \
--reset-dataloader \
--reset-meters \
--required-batch-size-multiple 1 \
--init-token 0 \
--arch roberta_large \
--criterion sentence_multiclass_prediction \
--multi-class \
--num-classes $NUM_CLASSES \
--dropout 0.1 \
--attention-dropout 0.1 \
--weight-decay 0.0 \
--optimizer adam \
--adam-betas "(0.9, 0.98)" \
--adam-eps 1e-06 \
--clip-norm 0.0 \
--lr-scheduler polynomial_decay \
--lr  2e-5 \
--total-num-update  7790 \
--warmup-updates 779  \
--max-epoch 1 \
--best-checkpoint-metric f1 \
--maximize-best-checkpoint-metric  \
--log-format simple \
--log-interval 200  \
--threshold-loss-scale 1  \
--ddp-backend no_c10d  \
--recall-scale 1.3 | tee -a $PT_SAVE_DIR/training.log
