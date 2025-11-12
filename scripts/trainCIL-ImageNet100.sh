#!/bin/bash

python trainCIL.py --config 'exps/podnet-imagenet100.json'
python trainCIL.py --config 'exps/wa-imagenet100.json'
python trainCIL.py --config 'exps/icarl-imagenet100.json'
python trainCIL.py --config 'exps/replay-imagenet100.json'
python trainCIL.py --config 'exps/memo-imagenet100.json'
python trainCIL.py --config 'exps/der-imagenet100.json'
python trainCIL.py --config 'exps/bic-imagenet100.json'
python trainCIL.py --config 'exps/foster-imagenet100.json'
python trainCIL.py --config 'exps/finetune-imagenet100.json'