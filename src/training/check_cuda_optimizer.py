#!/usr/bin/env python3
"""Select physical GPU before torch import; test tiny optimizer tensors only."""
import argparse
import json
from device_bootstrap import prepare_server_environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',default='2')
    p.add_argument('--profile',choices=['research','debug'],default='research')
    p.add_argument('--expected-gpu',default='H200')
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--micro-batch',type=int,default=2)
    args = p.parse_args()
    prepare_server_environment(args)
    import torch
    from v76_optimizer import optimizer_contract_probe
    torch.set_num_threads(args.cpu_threads)
    result = optimizer_contract_probe('cpu' if args.profile=='debug' else 'cuda:0')
    print('V76_OPTIMIZER_CHECK',json.dumps(result),flush=True)


if __name__=='__main__':
    main()
