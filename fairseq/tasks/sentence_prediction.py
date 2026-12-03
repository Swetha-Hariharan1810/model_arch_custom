# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os

import numpy as np

from fairseq import utils
from fairseq.data import (
    ConcatSentencesDataset,
    data_utils,
    Dictionary,
    IdDataset,
    NestedDictionaryDataset,
    NumSamplesDataset,
    NumSentenceDataset,
    NumelDataset,
    OffsetTokensDataset,
    OneHotMaskDataset,
    PrependTokenDataset,
    RawLabelDataset,
    RightPadDataset,
    RollDataset,
    SortDataset,
    StripTokenDataset,
)
from fairseq.data.shorten_dataset import maybe_shorten_dataset
from fairseq.tasks import FairseqTask, register_task


logger = logging.getLogger(__name__)


@register_task('sentence_prediction')
class SentencePredictionTask(FairseqTask):
    """
    Sentence (or sentence pair) prediction (classification or regression) task.

    Args:
        dictionary (Dictionary): the dictionary for the input of the task
    """

    @staticmethod
    def add_args(parser):
        """Add task-specific arguments to the parser."""
        parser.add_argument('data', metavar='FILE',
                            help='file prefix for data')
        parser.add_argument('--num-classes', type=int, default=-1,
                            help='number of classes or regression targets')
        parser.add_argument('--class-dense-custom', '--list', help='''define architecture for the classification dense layers, 
                            layers between the classification head and the output layer(num classes)''', 
                            type=lambda s: [int(item) for item in s.split(',')])
        parser.add_argument('--init-token', type=int, default=None,
                            help='add token at the beginning of each batch item')
        parser.add_argument('--separator-token', type=int, default=None,
                            help='add separator token between inputs')
        parser.add_argument('--regression-target', action='store_true', default=False)
        parser.add_argument('--no-shuffle', action='store_true', default=False)
        parser.add_argument('--shorten-method', default='none',
                            choices=['none', 'truncate', 'btruncate', 'random_crop'],
                            help='if not none, shorten sequences that exceed --tokens-per-sample')
        parser.add_argument('--shorten-data-split-list', default='',
                            help='comma-separated list of dataset splits to apply shortening to, '
                                 'e.g., "train,valid" (default: all dataset splits)')
        parser.add_argument('--add-prev-output-tokens', action='store_true', default=False,
                            help='add prev_output_tokens to sample, used for encoder-decoder arch')
        parser.add_argument('--hierarchical-encoder', default=False, action='store_true',
                            help='use hierarchical pretrain')
        parser.add_argument('--hierarchical-size', default=3, type=int,
                            help='fixed hierachical size')
        parser.add_argument('--hierarchical-attention', action='store_true', default=False,
                            help='apply hierarchical attention on source side')
        parser.add_argument('--num-buckets', default=0, type = int,
                            help='args help tpu run faster')
        parser.add_argument('--segment-embedding', action='store_true', default=False,
                            help="use segment embedding for multiple turn classification")

    def __init__(self, args, data_dictionary, label_dictionary, segment_dictionary):
        super().__init__(args)
        self.dictionary = data_dictionary
        self._label_dictionary = label_dictionary
        self.segment_dictionary = segment_dictionary
        if not hasattr(args, 'max_positions'):
            self._max_positions = (
                args.max_source_positions,
                args.max_target_positions,
            )
        else:
            self._max_positions = args.max_positions
        args.tokens_per_sample = self._max_positions

    @classmethod
    def load_dictionary(cls, args, filename, source=True):
        """Load the dictionary from the filename

        Args:
            filename (str): the filename
        """
        dictionary = Dictionary.load(filename)
        dictionary.add_symbol('<mask>')
        return dictionary

    @classmethod
    def setup_task(cls, args, **kwargs):
        assert args.num_classes > 0, 'Must set --num-classes'

        # load data dictionary
        data_dict = cls.load_dictionary(
            args,
            os.path.join(args.data, 'input0', 'dict.txt'),
            source=True,
        )
        logger.info('[input] dictionary: {} types'.format(len(data_dict)))

        label_dict = None
        if not args.regression_target:
            # load label dictionary
            label_dict = cls.load_dictionary(
                args,
                os.path.join(args.data, 'label', 'dict.txt'),
                source=False,
            )
            logger.info('[label] dictionary: {} types'.format(len(label_dict)))
        else:
            label_dict = data_dict

        if args.segment_embedding:
            segment_dict = cls.load_dictionary(
                args,
                os.path.join(args.data, 'segmentinput0', 'dict.txt'),
                source=False,
            )
            args.num_segments = len(segment_dict)
        else:
            segment_dict = None
            args.num_segments = 0

        return SentencePredictionTask(args, data_dict, label_dict, segment_dict)

    def load_dataset(self, split, combine=False, **kwargs):
        """Load a given dataset split (e.g., train, valid, test)."""
        def get_path(type, split):
            return os.path.join(self.args.data, type, split)

        def make_dataset(type, dictionary):
            split_path = get_path(type, split)

            dataset = data_utils.load_indexed_dataset(
                split_path,
                dictionary,
                self.args.dataset_impl,
                combine=combine,
            )
            return dataset

        if self.args.hierarchical_attention:
            self.args.init_token = self.dictionary.bos()
            self.args.separator_token = self.dictionary.bos()

        input0 = make_dataset('input0', self.source_dictionary)
        assert input0 is not None, 'could not find dataset: {}'.format(get_path(type, split))
        input1 = make_dataset('input1', self.source_dictionary)

        if self.segment_dictionary is not None:
            segment0 = make_dataset('segmentinput0', self.segment_dictionary)
            segment1 = make_dataset('segmentinput1', self.segment_dictionary)

        segment0 = None
        if self.args.init_token is not None:
            input0 = PrependTokenDataset(input0, self.args.init_token)
            if self.segment_dictionary is not None:
                segment0 = PrependTokenDataset(segment0, self.segment_dictionary.bos())

        if input1 is None:
            src_tokens = input0
            segment = segment0
        else:
            if self.args.separator_token is not None:
                input1 = PrependTokenDataset(input1, self.dictionary.eos())
                segment1 = PrependTokenDataset(segment1, self.segment_dictionary.eos())

            src_tokens = ConcatSentencesDataset(input0, input1)
            if self.segment_dictionary is not None:
                segment = ConcatSentencesDataset(segment0, segment1)

        with data_utils.numpy_seed(self.args.seed):
            shuffle = np.random.permutation(len(src_tokens))

        src_tokens = maybe_shorten_dataset(
            src_tokens,
            split,
            self.args.shorten_data_split_list,
            self.args.shorten_method,
            self.args.max_positions,
            self.args.seed,
        )

        if self.segment_dictionary is not None:
            segment = maybe_shorten_dataset(
                segment,
                split,
                self.args.shorten_data_split_list,
                self.args.shorten_method,
                self.args.max_positions,
                self.args.seed,
            )

        if self.args.num_buckets > 0:
            from fairseq.data import BucketPadLengthDataset
            src_tokens = BucketPadLengthDataset(
                src_tokens,
                sizes=src_tokens.sizes,
                num_buckets=self.args.num_buckets,
                pad_idx=self.dictionary.pad(),
                left_pad=False,
            )
            logger.info('bucketing source lengths: {}'.format(list(src_tokens.buckets)))

        dataset = {
            'id': IdDataset(),
            'net_input': {
                'src_tokens': RightPadDataset(
                    src_tokens,
                    pad_idx=self.source_dictionary.pad(),
                ),
                'src_lengths': NumelDataset(src_tokens, reduce=False),
                'one_hot_mask': 
                                    OneHotMaskDataset(
                                        src_tokens,
                                        self.source_dictionary.eos(),
                                        self.args.hierarchical_size,
                                    ) \
                                    if self.args.hierarchical_encoder
                                    else None,
                'hierarchical_attn_padding_mask':
                                    NumSentenceDataset(
                                        src_tokens, 
                                        self.source_dictionary.eos(),
                                        self.args.hierarchical_size,
                                    ) \
                                    if self.args.hierarchical_encoder
                                    else None,
                'segment_labels': RightPadDataset(
                    segment,
                    pad_idx=self.segment_dictionary.pad(),
                ) if self.segment_dictionary is not None else None,
			
            },
            'nsentences': NumSamplesDataset(),
            'ntokens': NumelDataset(src_tokens, reduce=True),
        }

        if self.args.add_prev_output_tokens:
            prev_tokens_dataset = RightPadDataset(
                RollDataset(src_tokens, 1),
                pad_idx=self.dictionary.pad(),
            )
            dataset['net_input'].update(
                prev_output_tokens=prev_tokens_dataset,
            )

        if not self.args.regression_target:
            label_dataset = make_dataset('label', self.label_dictionary)
            if label_dataset is not None:
                self.args.multi_class = getattr(self.args, "multi_class", None)
                if not self.args.multi_class:
                    dataset.update(
                        target=OffsetTokensDataset(
                            StripTokenDataset(
                                label_dataset,
                                id_to_strip=self.label_dictionary.eos(),
                            ),
                            offset=-self.label_dictionary.nspecial,
                        )
                    )
                else:
                    dataset.update(
                        target=RightPadDataset(
                            StripTokenDataset(
                                label_dataset,
                                id_to_strip=self.label_dictionary.eos(),
                            ),
                            pad_idx=self.label_dictionary.pad(),
                        )
                    )

                    for sample in dataset['target']:
                        print(sample)
        else:
            label_path = "{0}.label".format(get_path('label', split))
            if os.path.exists(label_path):

                def parse_regression_target(i, line):
                    values = line.split()
                    assert len(values) == self.args.num_classes, \
                        f'expected num_classes={self.args.num_classes} regression target values on line {i}, found: "{line}"'
                    return [float(x) for x in values]

                with open(label_path) as h:
                    dataset.update(
                        target=RawLabelDataset([
                            parse_regression_target(i, line.strip())
                            for i, line in enumerate(h.readlines())
                        ])
                    )

        nested_dataset = NestedDictionaryDataset(
            dataset,
            sizes=[src_tokens.sizes],
        )

        if self.args.no_shuffle:
            dataset = nested_dataset
        else:
            dataset = SortDataset(
                nested_dataset,
                # shuffle
                sort_order=[shuffle],
            )

        logger.info("Loaded {0} with #samples: {1}".format(split, len(dataset)))

        self.datasets[split] = dataset
        return self.datasets[split]

    def build_model(self, args):
        from fairseq import models
        model = models.build_model(args, self)

        self.args.class_dense_custom = getattr(self.args, 'class_dense_custom', None)
        model.register_classification_head(
            getattr(args, 'classification_head_name', 'sentence_classification_head'),
            num_classes=self.args.num_classes,
            class_dense_custom = self.args.class_dense_custom
        )

        return model

    def max_positions(self):
        return self._max_positions

    @property
    def source_dictionary(self):
        return self.dictionary

    @property
    def target_dictionary(self):
        return self.dictionary

    @property
    def label_dictionary(self):
        return self._label_dictionary
