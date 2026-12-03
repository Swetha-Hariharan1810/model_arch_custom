# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import torch
import torch.nn.functional as F

from fairseq import metrics, utils
from fairseq.criterions import FairseqCriterion, register_criterion


def label_smoothed_nll_loss(lprobs, target, epsilon, ignore_index=None, reduce=True, token_vocab_mask=None):
    if target.dim() == lprobs.dim() - 1:
        target = target.unsqueeze(-1)
    nll_loss = -lprobs.gather(dim=-1, index=target)
    if token_vocab_mask is not None:
        smooth_loss = -(lprobs * token_vocab_mask).sum(dim=-1, keepdim=True)
    else:
        smooth_loss = -lprobs.sum(dim=-1, keepdim=True)
    if ignore_index is not None:
        pad_mask = target.eq(ignore_index)
        nll_loss.masked_fill_(pad_mask, 0.)
        smooth_loss.masked_fill_(pad_mask, 0.)
    else:
        nll_loss = nll_loss.squeeze(-1)
        smooth_loss = smooth_loss.squeeze(-1)
    if reduce:
        nll_loss = nll_loss.sum()
        smooth_loss = smooth_loss.sum()
    if token_vocab_mask is not None:
        eps_i = epsilon / token_vocab_mask.sum(-1).float().mean()
    else:
        eps_i = epsilon / lprobs.size(-1)
    loss = (1. - epsilon) * nll_loss + eps_i * smooth_loss
    return loss, nll_loss


@register_criterion('label_smoothed_cross_entropy')
class LabelSmoothedCrossEntropyCriterion(FairseqCriterion):

    def __init__(self, task, sentence_avg, label_smoothing, f1, penalty_on_extra_word, auxiliary_alpha):
        super().__init__(task)
        self.sentence_avg = sentence_avg
        self.eps = label_smoothing
        self.f1 = f1
        self.penalty_on_extra_word = penalty_on_extra_word
        self.auxiliary_alpha = auxiliary_alpha

    @staticmethod
    def add_args(parser):
        """Add criterion-specific arguments to the parser."""
        # fmt: off
        parser.add_argument('--label-smoothing', default=0., type=float, metavar='D',
                            help='epsilon for label smoothing, 0 means no label smoothing')
        parser.add_argument('--f1', action='store_true', default=False)
        parser.add_argument('--penalty-on-extra-word', action='store_true', default=False)
        parser.add_argument('--auxiliary-alpha', default=0.0, type=float, metavar='D',
                            help='alpha for auxiliary loss')
        # fmt: on

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        net_output = model(**sample['net_input'])
        loss, nll_loss = self.compute_loss(model, net_output, sample, reduce=reduce)
        sample_size = sample['target'].size(0) if self.sentence_avg else sample['ntokens']
        logging_output = {
            'loss': loss.data,
            'nll_loss': nll_loss.data,
            'ntokens': sample['ntokens'],
            'nsentences': sample['target'].size(0),
            'sample_size': sample_size,
        }
        if self.f1:
            preds = net_output[0].argmax(dim=-1).view(-1)
            targets = model.get_targets(sample, net_output).view(-1)
            TP = ((preds == 5) & (targets == 5)).sum()
            FP = ((preds == 5) & (targets == 4)).sum()
            FN = ((preds == 4) & (targets == 5)).sum()
            logging_output['TP'] = TP
            logging_output['FP'] = FP
            logging_output['FN'] = FN
        if self.task.args.auxiliary_loss:
            auxiliary_loss, auxiliary_lprobs, auxiliary_target = self.compute_auxiliary_loss(net_output, sample, reduce=reduce)
            auxiliary_preds = auxiliary_lprobs.argmax(dim=-1).view(-1)
            logging_output['auxiliary_loss'] = auxiliary_loss.data
            loss = auxiliary_loss * self.auxiliary_alpha + loss
            logging_output['loss'] = loss.data
            TP = ((auxiliary_preds == 1) & (auxiliary_target == 1)).sum()
            FP = ((auxiliary_preds == 1) & (auxiliary_target == 0)).sum()
            FN = ((auxiliary_preds == 0) & (auxiliary_target == 1)).sum()
            logging_output['TP'] = TP
            logging_output['FP'] = FP
            logging_output['FN'] = FN
        return loss, sample_size, logging_output

    def compute_loss(self, model, net_output, sample, reduce=True):
        src_tokens = sample['net_input']['src_tokens']
        target =model.get_targets(sample, net_output)
        lprobs = model.get_normalized_probs(net_output, log_probs=True)
        if self.penalty_on_extra_word:
            token_vocab = torch.cat([src_tokens, target], dim=1)
            token_vocab_mask = (F.one_hot(token_vocab, num_classes=lprobs.size(-1)).sum(dim=1) > 0).long()
            token_vocab_mask = token_vocab_mask.unsqueeze(1).repeat(1, lprobs.size(1), 1).view(-1, lprobs.size(-1))
        else:
            token_vocab_mask = None
        lprobs = lprobs.view(-1, lprobs.size(-1))
        target = target.view(-1)
        loss, nll_loss = label_smoothed_nll_loss(
            lprobs, target, self.eps, ignore_index=self.padding_idx, reduce=reduce, token_vocab_mask=token_vocab_mask,
        )
        return loss, nll_loss
    
    def compute_auxiliary_loss(self, net_output, sample, reduce=True):
        auxiliary_output = net_output[1]['auxiliary']
        eos_mask = sample['target'].eq(self.task.target_dictionary.eos())
        auxiliary_output = auxiliary_output[eos_mask]
        auxiliary_output = auxiliary_output.view(-1, auxiliary_output.size(-1))
        auxiliary_lprobs = F.log_softmax(auxiliary_output, dim=-1, dtype=torch.float32)
        auxiliary_target = sample['auxiliary'].view(-1)
        auxiliary_loss = F.nll_loss(auxiliary_lprobs, auxiliary_target, reduction='sum' if reduce else None)
        return auxiliary_loss, auxiliary_lprobs, auxiliary_target

    @staticmethod
    def reduce_metrics(logging_outputs) -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get('loss', 0) for log in logging_outputs)
        nll_loss_sum = sum(log.get('nll_loss', 0) for log in logging_outputs)
        ntokens = sum(log.get('ntokens', 0) for log in logging_outputs)
        sample_size = sum(log.get('sample_size', 0) for log in logging_outputs)
        nsentences = sum(log.get('nsentences', 0) for log in logging_outputs)

        metrics.log_scalar('loss', loss_sum / sample_size / math.log(2), sample_size, round=3)
        metrics.log_scalar('nll_loss', nll_loss_sum / ntokens / math.log(2), ntokens, round=3)
        metrics.log_derived('ppl', lambda meters: utils.get_perplexity(meters['nll_loss'].avg))

        tp = sum(log.get('TP', 0) for log in logging_outputs)
        fp = sum(log.get('FP', 0) for log in logging_outputs)
        fn = sum(log.get('FN', 0) for log in logging_outputs)
        precision = tp * 100.0 / (tp + fp + 1e-20)
        recall = tp * 100.0 / (tp + fn + 1e-20)
        f1 = precision * recall * 2.0 / (precision + recall + 1e-20)
        if not (tp == 0 and fp == 0  and fn == 0):
            metrics.log_scalar('precision', precision, sample_size, round=2)
            metrics.log_scalar('recall', recall, sample_size, round=2)
            metrics.log_scalar('f1', f1, sample_size, round=2)
        auxiliary_loss_sum = sum(log.get('auxiliary_loss', 0) for log in logging_outputs)
        if auxiliary_loss_sum != 0:
            metrics.log_scalar('auxiliary_loss', auxiliary_loss_sum / nsentences / math.log(2), nsentences, round=3)

    @staticmethod
    def logging_outputs_can_be_summed() -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return True
