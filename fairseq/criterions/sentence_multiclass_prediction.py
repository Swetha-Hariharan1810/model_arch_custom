# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import ast

import torch
import torch.nn.functional as F

from fairseq import metrics, utils
from fairseq.criterions import FairseqCriterion, register_criterion


@register_criterion('sentence_multiclass_prediction')
class SentenceMulticlassPredictionCriterion(FairseqCriterion):

    def __init__(self, task, classification_head_name, regression_target, alpha, gamma, multi_class, recall_scale, label_level_break=None, label_level_scalar=None, extra_level_loss_scale=0.0):
        super().__init__(task)
        self.classification_head_name = classification_head_name
        self.regression_target = regression_target
        if alpha is not None:
            alpha = ast.literal_eval(alpha) 
            if isinstance(alpha, list): self.alpha = torch.Tensor(alpha)
            if isinstance(alpha,(float, int)): self.alpha = torch.Tensor([alpha, 1-alpha]) # this is for binary class
        else:
            self.alpha = None
        self.gamma = gamma
        self.multi_class = multi_class
        self.recall_scale = recall_scale
        if label_level_break is not None:
            assert label_level_scalar is not None
            label_level_break = ast.literal_eval(label_level_break)
            label_level_scalar = ast.literal_eval(label_level_scalar)
            assert len(label_level_break) == len(label_level_scalar)
            self.label_level_scalar = []
            for scalar, number in zip(label_level_scalar, label_level_break):
                self.label_level_scalar.extend([scalar for _ in range(number)])
        else:
            self.label_level_scalar = None
        self.extra_level_loss_scale = extra_level_loss_scale


    @staticmethod
    def add_args(parser):
        # fmt: off
        parser.add_argument('--classification-head-name',
                            default='sentence_classification_head',
                            help='name of the classification head to use')
        parser.add_argument('--alpha', default=None, help='a list of class weights')
        parser.add_argument('--gamma', default=0, type=float, help='focal loss variable gamma')
        parser.add_argument('--multi-class', action='store_true', default=False)
        parser.add_argument('--recall-scale', help='Use higher value than 1 for unbalanced classes, default 1', default=1.0, type=float)
        parser.add_argument('--label-level-break', help='level break down', type=str, default=None)
        parser.add_argument('--label-level-scalar', help='level loss scalar, length for this list should be the same as that in label_level_break', type=str, default=None)
        parser.add_argument('--extra-level-loss-scale', default=0.0, type=float, help='if add extra loss from different levels')
        # fmt: on

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        assert (
            hasattr(model, 'classification_heads')
            and self.classification_head_name in model.classification_heads
        ), 'model must provide sentence classification head for --criterion=sentence_prediction'

        logits, _ = model(
            **sample['net_input'],
            features_only=True,
            classification_head_name=self.classification_head_name,

        )
        print("===input source===")
        print(sample['net_input'])
        torch.save(sample['net_input']['src_tokens'],
        "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/v3-lv1-bin/src_tokens.pt")
        torch.save(sample['net_input']['src_lengths'],
        "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/v3-lv1-bin/src_lengths.pt")
        if self.multi_class:
            targets = model.get_targets(sample, [logits])
            assert len(targets.size()) == 2
            print("===input targets===")
            print(targets.shape)
            print(targets)
            targets = F.one_hot(targets.long(), num_classes=logits.size(-1) + 4)
            targets = targets.sum(dim=1)[:, 4:]
        else:
            targets = model.get_targets(sample, [logits]).view(-1)
        sample_size = targets.numel()

        loss = None

        if self.multi_class:
            pos_weight = torch.FloatTensor([self.recall_scale]).type_as(logits)
            if self.label_level_scalar is not None:
                assert len(self.label_level_scalar) == targets.size(-1)
                weights = torch.FloatTensor(self.label_level_scalar).unsqueeze(0).repeat(targets.size(0), 1).type_as(logits)
            else:
                weights = None
            loss = F.binary_cross_entropy_with_logits(logits, targets.float(), weight=weights, pos_weight=pos_weight, reduction='sum')
        else:
            probs = torch.sigmoid(logits.view(-1, 1))
            softmax = torch.cat([1 - probs, probs], dim=-1)
            lprobs = torch.log(softmax)

            lprobs = F.log_softmax(logits, dim=-1, dtype=torch.float32)
            if self.gamma > 0:
                prob = torch.exp(lprobs)
                lprobs = ((1 - prob) ** self.gamma) * lprobs
            if self.alpha is not None:
                self.alpha = self.alpha.type_as(lprobs)
            loss = F.nll_loss(lprobs, targets.contiguous().view(-1), weight=self.alpha, reduction='sum')

        if self.extra_level_loss_scale > 0 and self.multi_class:
            targets_upper_level, _ = targets.view(targets.size(0), -1, 2).max(-1)
            logits_upper_level, _ = logits.view(logits.size(0), -1, 2).max(-1)
            loss += self.extra_level_loss_scale * F.binary_cross_entropy_with_logits(logits_upper_level, targets_upper_level.float(), pos_weight=pos_weight, reduction='sum')

        logging_output = {
            'loss': loss.data,
            'ntokens': sample['ntokens'],
            'nsentences': sample_size,
            'sample_size': sample_size,
        }
        if not self.regression_target:
            if self.multi_class:
                torch.save(torch.nn.Sigmoid()(logits),
                    "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/v3-lv1-bin/probs_check.pt")
                print("===pred results===")
                print(torch.nn.Sigmoid()(logits)) 
                preds = (torch.nn.Sigmoid()(logits) > 0.5).long()
                print(preds)
                print(targets)
            else:
            	preds = logits.argmax(dim=1)
            logging_output['ncorrect'] = (preds == targets).sum()
            TP = ((preds == 1) & (targets == 1)).sum()
            FP = ((preds == 1) & (targets == 0)).sum()
            FN = ((preds == 0) & (targets == 1)).sum()
            logging_output['TP'] = TP
            logging_output['FP'] = FP

            logging_output['FN'] = FN

        return loss, sample_size, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs) -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get('loss', 0) for log in logging_outputs)
        ntokens = sum(log.get('ntokens', 0) for log in logging_outputs)
        nsentences = sum(log.get('nsentences', 0) for log in logging_outputs)
        sample_size = sum(log.get('sample_size', 0) for log in logging_outputs)

        metrics.log_scalar('loss', loss_sum / sample_size / math.log(2), sample_size, round=3)
        if sample_size != ntokens:
            metrics.log_scalar('nll_loss', loss_sum / ntokens / math.log(2), ntokens, round=3)

        if len(logging_outputs) > 0 and 'ncorrect' in logging_outputs[0]:
            ncorrect = sum(log.get('ncorrect', 0) for log in logging_outputs)
            metrics.log_scalar('accuracy', 100.0 * ncorrect / nsentences, nsentences, round=1)
            tp = sum(log.get('TP', 0) for log in logging_outputs)
            fp = sum(log.get('FP', 0) for log in logging_outputs)
            fn = sum(log.get('FN', 0) for log in logging_outputs)
            precision = tp * 100.0 / (tp + fp + 1e-20)
            recall = tp * 100.0 / (tp + fn)
            f1 = precision * recall * 2.0 / (precision + recall + 1e-20)
            metrics.log_scalar('precision', precision, nsentences, round = 2)
            metrics.log_scalar('recall', recall, nsentences, round = 2)
            metrics.log_scalar('f1', f1, nsentences, round = 2)

    @staticmethod
    def logging_outputs_can_be_summed() -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return True
