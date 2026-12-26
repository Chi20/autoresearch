"""Exploratory swaps of the two variable review runs. The third member stays fixed."""
from replay import MODELS,read_archive,replay
from itertools import product
import pandas as pd

def swaps(read):
    suffix=['','_run2','_run3']
    rows=[]
    for g,c in product(range(3),repeat=2):
        models=[MODELS[0]+suffix[g],MODELS[1]+suffix[c],MODELS[2]]
        r=replay(read,5,models)['unique_hits_of_100']
        rows.append(dict(gpt_run=g+1,opus_run=c+1,**r))
    df=pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv('sensitivity.csv',index=False)
    print('Mean only, not 9 independent trials')
    print(df.iloc[:,2:].mean().round(2))
    return df

if __name__=='__main__':
    swaps(read_archive())
