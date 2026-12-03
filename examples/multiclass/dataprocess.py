import pandas as pd 
import scipy 
import numpy as np 
import argparse 
from pathlib import Path 
from collections import Counter, defaultdict 
from skmultilearn.model_selection import iterative_train_test_split 
from sklearn.model_selection import train_test_split 
SEED=1234 

def combine_codes(dataframe, level = 3): 
    combined_codes = [] 
    for lev1, lev2, lev3 in zip(dataframe['Call Code Level 1'], dataframe['Call Code Level 2'], dataframe['Call Code Level 3']): 
        if level == 3:
            
            merged = f"{lev1}--{lev2}--{lev3}" if lev3 else ""
            
        elif level == 2: 
            merged = f"{lev1}--{lev2}" if lev2 else ""
        elif level == 1: 
            merged = f"{lev1}"
        merged = merged.encode('ascii', 'ignore').decode('ascii').replace('`', "'").replace("~@~Y", "'").strip()
        merged = merged.replace(' ', '_')
        combined_codes.append(merged)
    return combined_codes


def one_hot_df(df, one_hot_mapping, col = 'lv3'):
    y_dict_list = []
    y = list(df[col])

    for call_labels in y:
        op = [0]*len(one_hot_mapping)
        for label in call_labels.split():
            op[one_hot_mapping[label]] = 1
        y_dict_list.append(op)

    y_one_hot = pd.DataFrame.from_records(y_dict_list)

    return y_one_hot


def random_split(X, train_set_size):
    test_size = 1-train_set_size
    np.random.seed(SEED)
    X_train,  X_rest,  = train_test_split(
        X, test_size=test_size)


    np.random.seed(SEED)
    X_test, X_valid = train_test_split(
        X_rest, test_size=0.5)


    return X_train, X_test, X_valid



def stratified_split(X, y_one_hot, train_set_size):
    #X = X.reset_index()
    test_size = 1-train_set_size
    np.random.seed(SEED)
    X_train, y_train, X_rest, y_rest = iterative_train_test_split(
        X.values, scipy.sparse.csr_matrix(y_one_hot.values), test_size=test_size)

    X_train_df = pd.DataFrame(data=X_train, columns = X.columns)
    y_train_df = pd.DataFrame(y_train.toarray())
    X_rest_df = pd.DataFrame(data=X_rest, columns = X.columns)
    y_rest_df = pd.DataFrame(y_rest.toarray())

    np.random.seed(SEED)
    X_test, y_test, X_valid, y_valid = iterative_train_test_split(
        X_rest_df.values, scipy.sparse.csr_matrix(y_rest_df.values), test_size=0.5)

    X_test_df = pd.DataFrame(data=X_test, columns = X.columns)
    y_test_df = pd.DataFrame(y_test.toarray())
    X_valid_df = pd.DataFrame(data=X_valid, columns = X.columns)
    y_valid_df = pd.DataFrame(y_valid.toarray())
    return {"train": (X_train_df, y_train_df), "test": (X_test_df, y_test_df), "valid": (X_valid_df, y_valid_df)}

def save_stats(df, data_dir, split, col = 'lv3'):
    lv1_counts = defaultdict(int)
    lv2_counts = defaultdict(int)
    lv3_counts = defaultdict(int)
    for codes in df[col]:
        for code in codes.split():
            lv3_counts[code] += 1
            lv2_counts['--'.join(code.split('--')[:-1])] += 1
            lv1_counts[code.split('--')[0]] += 1
    df_lv1 = pd.DataFrame(lv1_counts, index = ['percent'])

    df_lv2 = pd.DataFrame(lv2_counts, index = ['percent'])
 
    df_lv3 = pd.DataFrame(lv3_counts, index = ['percent'])
    df1_percent = df_lv1.apply(lambda x: x.astype(float)*100/df_lv1.sum(axis=1)).sort_values(ascending=False, by=['percent'], axis=1)
    df2_percent = df_lv2.apply(lambda x: x.astype(float)*100/df_lv2.sum(axis=1)).sort_values(ascending=False, by=['percent'], axis=1)
    df3_percent = df_lv3.apply(lambda x: x.astype(float)*100/df_lv3.sum(axis=1)).sort_values(ascending=False, by=['percent'], axis=1)
    
    df1_percent.to_csv(data_dir / f"{split}_lv1.csv")
    df2_percent.to_csv(data_dir / f"{split}_lv2.csv")
    df3_percent.to_csv(data_dir / f"{split}_lv3.csv")

def create_file(df, cols, filename, output_len = -1):
    with open(filename, 'w') as f:
        output = ""
        for (idx, values) in enumerate(zip(*[df[c] for c in cols])):
            if output_len != -1 and idx == output_len:
                break
            try:
                f.write(" ".join(values) + '\n')
            except:
                breakpoint()
      

def create_dict(df, col, filename):
    cnts = defaultdict(int)
    for codes in df[col]:
        for c in codes.split():
            cnts[c] += 1

    with open(filename, 'w') as f:
        for c in sorted(cnts, key=lambda c: -cnts[c]):
            f.write(f"{c} {cnts[c]}\n")


def get_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter    
    )
    parser.add_argument(
        "--version",
        "-v",
        type=str,
        required=True,
        help="data version")
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        required=True,
        help="Output directory to write processed data")
    parser.add_argument(
        "--output-len",
        "-l",
        type=int,
        required=False,
        default=-1,
        help="how many lines to print from each split, default(-1) means print all")
    parser.add_argument(
        "--out-cls",
        "-c",
        type=str,
        default='all',
        required=False,
        help="which level of call code classes to include in the output, defaulted to all(lv1, lv2, lv3)")
    parser.add_argument(
        "--data-type",
        "-t",
        type=str,
        default='summaries',
        help="source text type to be extracted(summaries, transcripts)")
    parser.add_argument(
        "--label-dict",
        "-i",
        type=str,
        default="",
        required=False,
        help="label and label counts to load for filtering input data")
    parser.add_argument(
        "--lv2-th",
        type=int,
        default=30,
        required=False,
        help="level 2 label counts threshold for filtering")
    parser.add_argument(
        "--lv3-th",
        type=int,
        default=30,
        required=False,
        help="level 3 label counts threshold for filtering")
    parser.add_argument(
        "--valid-set",
        type=str,
        default="",
        required=False,
        help="valid data set to exclude from training")

    return parser


def convert_to_na(df, col, codes_freq, freq_th, na_str = "##NA"):
    def convert(x):
        if x in codes_freq:
            if codes_freq[x] >= freq_th:
                return x
            else:

                return na_str
        else:
            print(f"{x} not in freq file")
            codes = x.split('--')
            if len(codes) == 3:
                if f"{codes[0]}--{codes[1]}" in codes_freq:
                    #return f"{codes[0]}--{codes[1]}--##NA"
                    return f"{codes[0]}--##NA--##NA"
                else:
                    return f"{codes[0]}--##NA--##NA"
            elif len(codes) ==2:
                return f"{codes[0]}--##NA"
            else:
                return "##NA"
            #codes = x.split('--')
            #if len(codes) ==1:
            #    return x
            #else:
            #    return na_str
    df.loc[:, col] = df[col].apply(convert)
def main(data_file, args):
    
    df = pd.read_csv(data_file, encoding='cp1252')
    output_len = args.output_len
    label_dict = args.label_dict

    output_path = Path(args.output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    #STEP1: filter out non-ascii characters

    def clean_str(t):
        if isinstance(t, int) or isinstance(t, float):
            return t
        return t.encode('ascii', 'ignore').decode('ascii').replace('`', "'").replace("’", "").strip()

    df = df.dropna(subset=[args.data_type])
    df = df.fillna('##NA') 
    df[args.data_type] = df[args.data_type].str.replace('\n', ' ')
    df2 = df.applymap(clean_str)
    #STEP2: combine different levles of codes and filter out non-common codes
    df2.loc[:, "lv3"] = combine_codes(df2, level = 3)
    df2.loc[:, "lv2" ] = combine_codes(df2, level = 2)
    df2.loc[:, "lv1" ] = combine_codes(df2, level = 1)
    codes_freq = {}
    with open(label_dict) as f:
        for line in f:
            code, cnt = line.strip().split()
            codes_freq[code] = int(cnt)      
            

    #df3 = df2[df2["lv3"].isin(common_lv3_codes)].copy()
    #STEP3: delete unused columns
    convert_to_na(df2, 'lv2', codes_freq, args.lv2_th)
    convert_to_na(df2, 'lv3', codes_freq, args.lv3_th)
    df3 = df2
    all_lv3_codes = [ pair[0] for pair in Counter(df3['lv3']).most_common() if pair[0]]
    
    print(f"total level 3 codes: {len(all_lv3_codes)}")
    codes_onehot_mapping = { c: i for (i, c) in enumerate(all_lv3_codes) }
    reverse_onehot_mapping = { i:c for (i,c) in enumerate(all_lv3_codes) }
    
    df4 = df3.drop(['Call Code Level 1', 'Call Code Level 2', 'Call Code Level 3'], axis = 1)
    print(df4.columns)
    #STEP4: group codes by the same file name( one to many mapping from call to codes)
    df5 = df4.groupby(['filenames']).apply(lambda x: pd.Series({'filenames': x.name, args.data_type: x[args.data_type].iloc[0], "lv1": ' '.join(set(x.lv1)), "lv2": ' '.join(set(x.lv2)), "lv3": ' '.join(set(x.lv3))}))
    #reversed = [' '.join([ reverse_onehot_mapping[i] for (i, c) in enumerate(onehots.to_list()) if c == 1 ]) for (_, onehots) in lv3_onehots.iterrows() ]
    #print(labels['lv3'].tolist()[:3])
    #print(reversed[:3])
    # filter out summaries less or equal to 3 words
    
    print(f"Before filter out short summares: {len(df5)} records")
    df5 = df5[df5[args.data_type].map(lambda x: len(x.split()) > 3)]
    print(f"After filter out short summaries: {len(df5)} records")
    save_stats(df5, output_path, 'all')
    df5.to_csv(output_path / "all_grouped.csv", index=False)

    
    out_levels = ['lv1', 'lv2', 'lv3'] if args.out_cls == 'all' else [args.out_cls ]
    if args.valid_set:
        
        print(f"Use {args.valid_set} to filter out training data")
        valid_set = set()
        with open(args.valid_set) as fv:
            for line in fv:
                try:
                    v = float(line.strip())
                except ValueError:
                    v = line.strip()

                valid_set.add(v)

        print(f"Before filtering: {len(df5)} records")
        df5 = df5[~df5["filenames"].isin(valid_set)].copy()
        print(f"After filtering: {len(df5)} records")


    lv3_onehots = one_hot_df(df5, codes_onehot_mapping)
    data_splits= stratified_split(df5, lv3_onehots, 0.97)

    #STEP5: write train, valid, test, files

    for split in ["train", "valid", "test"]:
        (x, y) = data_splits[split]
        
        save_stats(x, output_path, split)
        x.to_csv(output_path/f"{split}.csv")
        #create_file(x, cols=['filenames'], filename=output_path / f"{split}.{args.version}.filenames")
        create_file(x, cols=[args.data_type], filename=output_path / f"{split}.{args.version}.{args.data_type}.raw",
            output_len=output_len)
        create_file(x, cols=out_levels, filename=output_path / f"{split}.{args.version}.label", output_len=output_len)
    
        create_dict(x, col='lv3', filename=output_path / f"{split}.lv3.dict")
        create_dict(x, col='lv2', filename=output_path / f"{split}.lv2.dict")
        create_dict(x, col='lv1', filename=output_path / f"{split}.lv1.dict")


    

if __name__ == "__main__":
    #data_file = "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/3year_cll_notes_processed.csv"
    #data_file = "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/mapped_summary_code.csv"
    #data_file = "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/mapped_classification.csv"
    #data_file = "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/fixed_data/mapped_transcript_classification.csv"
    #data_file = "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/fixed_data/mapped_summary_classifiction_summ.csv"
    #data_file = "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/fixed_data/mapped_transcript_classification_trimed_transcripts.csv"
    
    #data_file = "/home/ubuntu/codebase/data/MDT_summary_mappings/classification/fixed_data/mapped_transcript_classification_fixed_feb_12.csv"
    data_file ="/home/ubuntu/codebase/data/MDT_summary_mappings/classification/fixed_data/mapped_transcript_classification_fixed_trimed_feb_15.csv"
    parser = get_parser()
    args = parser.parse_args()
    main(data_file, args) 
    
