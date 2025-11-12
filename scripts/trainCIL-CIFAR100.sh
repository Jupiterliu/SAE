#!/bin/bash

python trainCIL.py --config 'exps/podnet.json'
python trainCIL.py --config 'exps/wa.json'
python trainCIL.py --config 'exps/icarl.json'
python trainCIL.py --config 'exps/replay.json'
python trainCIL.py --config 'exps/memo.json'
python trainCIL.py --config 'exps/der.json'
python trainCIL.py --config 'exps/bic.json'
python trainCIL.py --config 'exps/foster.json'
python trainCIL.py --config 'exps/finetune.json'