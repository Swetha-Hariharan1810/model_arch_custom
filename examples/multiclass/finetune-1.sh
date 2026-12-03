DATA_BIN=$1
PT_SAVE_DIR_ROOT=$2
NUM_CLASSES=$3

for level_scaler in "[1.4,1.2,1]"

do

#level_break="[3,4,8]"
level_break=[6,17,85]


update_freq=2
lr=2e-05
total_update=11790

for pos_weight in 1.2
do
for lr in 5e-05 6e-05
do

for total_update in 12090
do

for update_freq in 2 3
do

scaler_prefix=`echo $level_scaler | sed 's/,/_/g' | sed 's/[^0-9._]//g'`
model_prefix=$pos_weight-${scaler_prefix}-lr${lr}-u${total_update}-f${update_freq}
PT_SAVE_DIR=${PT_SAVE_DIR_ROOT}-$model_prefix
echo  "start experiment with $model_prefix, from $PT_SAVE_DIR"

warmup=$(( $total_update / 10 ))
echo "warmup $warmup"

if [ -d $PT_SAVE_DIR ]
then
echo "$PT_SAVE_DIR exists, skipping"

else

mkdir $PT_SAVE_DIR

export PYTHONPATH=/home/ubuntu/codebase/src/model_arch_custom/
python -m train $DATA_BIN \
        --restore-file /home/ubuntu/codebase/data/models/roberta.large/model.pt --reset-optimizer --reset-dataloader --reset-meters \
        --save-dir $PT_SAVE_DIR --no-epoch-checkpoints \
        --max-positions 5500 --max-sentences 32 --max-tokens 8192 --update-freq ${update_freq} --required-batch-size-multiple 1 \
        --task sentence_prediction  --init-token 0 --arch roberta_large --criterion sentence_multiclass_prediction --multi-class --num-classes $NUM_CLASSES \
        --dropout 0.1 --attention-dropout 0.1  --weight-decay 0.0 \
        --optimizer adam --adam-betas "(0.9, 0.98)" --adam-eps 1e-06 --clip-norm 0.0 \
        --fp16 --fp16-init-scale 4 --threshold-loss-scale 1 --fp16-scale-window 128 \        --ddp-backend no_c10d \
        --lr-scheduler polynomial_decay --lr  ${lr} \
        --total-num-update ${total_update} --warmup-updates ${warmup} --max-update ${total_update} \
        --best-checkpoint-metric f1 --maximize-best-checkpoint-metric  \
        --log-format simple --log-interval 200 \
        --label-level-break "$level_break" --label-level-scalar "$level_scaler" --recall-scale $pos_weight &>>$PT_SAVE_DIR/training.log

best_f1=`grep 'best_f1' $PT_SAVE_DIR/training.log | tail -2 | awk '{print $NF}'`
echo "finish: $pos_weight  =>  best_f1: $best_f1"

if command -v aws &> /dev/null
then
python -c "import torch; cp = torch.load(\"$PT_SAVE_DIR/checkpoint_best.pt\"); del cp['last_optimizer_state']; torch.save(cp, \"$PT_SAVE_DIR/checkpoint_best.pt\");"
aws s3 cp $PT_SAVE_DIR/checkpoint_best.pt s3://birchai-train-s3-bucket/processed-data-ziyuan/checkpoints/${DATA_BIN##*/}/${model_prefix}.ckpt.pt
rm $PT_SAVE_DIR/*pt
fi

fi
done
done
done
done
done
