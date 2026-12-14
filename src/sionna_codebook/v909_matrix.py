"""Factorial PSNR/Acc experiment at fixed QoS limits."""
from itertools import product

BETAS = (3.2, 2.8, 2.4)
BASELINE = (3.2, 2.8)
TERM = dict(draws=3,radius_c=8,candidates=6,validation_beta=3.2,
            scope="fixed confirm plus tune; audit excluded")


def parse_betas(text):
    values = [float(p) for p in text.split(",")]
    if len(values) != len(set(values)) or any(p not in BETAS for p in values):
        raise ValueError("Use distinct beta values from 3.2, 2.8, 2.4")
    return [p for p in BETAS if p in values]


def case_id(psnr, acc):
    return f"P{round(10*psnr)}_A{round(10*acc)}"


def matrix_jobs(jobs, psnr_betas, acc_betas):
    if BASELINE[0] not in psnr_betas or BASELINE[1] not in acc_betas:
        raise ValueError("Include PSNR 3.2 and Acc 2.8 to preserve the V908 control baseline")
    result = []
    for original in jobs:
        for psnr, acc in product(psnr_betas,acc_betas):
            values = {}
            if psnr != 3.2:
                values["operating_psnr_beta"] = psnr
            if acc != 3.2:
                values["operating_accuracy_beta"] = acc
            result.append(dict(original,beta_case=case_id(psnr,acc),
                online_psnr_beta=psnr,online_acc_beta=acc,
                candidate=dict(original["candidate"],**values),stability=dict(original["stability"],**values),
                endpoint_comparison=dict(TERM)))
    return result
