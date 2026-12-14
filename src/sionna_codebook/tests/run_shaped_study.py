"""Explicit engineering simulation with small optimal rates and saturating quality.

This is NOT a reconstruction of missing neural measurements. It exercises a
different, prespecified analytic response shape using unchanged controller code.
Module-level registration also applies in Windows spawned worker processes.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import run_v83
import v82_fixtures
from v80_bank import BankView
from lab_data import digest
from v76_io import file_sha

class ShapedRawBank(v82_fixtures.StressRawBank):
    def __init__(self,snr,case):
        super().__init__(snr,'monotone')
        self.fixture_case=case
        self.sha256=digest(['explicit shaped analytic fixture',snr,case,file_sha(Path(__file__))])
        self._shaped={}
    def cell(self,context,key,draw):
        token=(context,key,draw)
        if token not in self._shaped:
            raw,cqi=super().cell(context,key,draw);values=raw.copy()
            c=int(key.split('_')[0][1:]);mode=key.split('_')[1];ray=context.startswith('rayleigh')
            old_loss={'slim':1.,'balanced':.35,'quality':0.}[mode]
            loss={'slim':1.8,'balanced':.5,'quality':0.}[mode]
            old_base=29+.27*c-2.5*ray-old_loss
            new_base=(28+12*(1-np.exp(-c/20))) if ray else (30+12.3*(1-np.exp(-c/25)))
            if self.fixture_case=='paper_shift_boundary' and ray:new_base-=.45
            values[:,0]+=new_base-loss-old_base
            rng=np.random.default_rng(80000+draw);rng.normal(size=5000);u=rng.random(5000)
            p=.78+.085*(1-np.exp(-c/16))-.005*ray-.008*loss
            if self.fixture_case=='paper_shift_boundary' and ray:p-=.012
            values[:,1]=(u<p).astype(float)
            self._shaped[token]=(values,cqi)
        return self._shaped[token]

_original_fixture=v82_fixtures.fixture
def fixture(snr,case):
    if case in ('paper_shaped','paper_shift_boundary'):return BankView(ShapedRawBank(snr,case),snr)
    return _original_fixture(snr,case)
v82_fixtures.fixture=fixture
_original_parser=run_v83.parser
def parser():
    p=_original_parser()
    next(a for a in p._actions if a.dest=='fixture_case').choices += ['paper_shaped','paper_shift_boundary']
    return p
run_v83.parser=parser

if __name__=='__main__':raise SystemExit(run_v83.main())
