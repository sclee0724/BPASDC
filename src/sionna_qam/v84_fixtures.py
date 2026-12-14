"""Explicit additional analytic stress shapes; never substitute for neural data."""
from pathlib import Path
import numpy as np
from v82_fixtures import StressRawBank,fixture as previous_fixture
from v80_bank import BankView
from lab_data import digest
from v76_io import file_sha


class SaturatingRawBank(StressRawBank):
    def __init__(self,snr,case):
        super().__init__(snr,'monotone');self.fixture_case=case
        self.sha256=digest(['v84 analytic saturation stress',snr,case,file_sha(Path(__file__))]);self._shaped={}

    def cell(self,context,key,draw):
        token=(context,key,draw)
        if token not in self._shaped:
            raw,cqi=super().cell(context,key,draw);values=raw.copy()
            c=int(key.split('_')[0][1:]);mode=key.split('_')[1];ray=context.startswith('rayleigh')
            old_loss={'slim':1.,'balanced':.35,'quality':0.}[mode]
            loss={'slim':1.8,'balanced':.5,'quality':0.}[mode]
            old_base=29+.27*c-2.5*ray-old_loss
            new_base=(28+12*(1-np.exp(-c/20))) if ray else (30+12.3*(1-np.exp(-c/25)))
            if self.fixture_case=='saturated_shift' and ray:new_base-=.45
            values[:,0]+=new_base-loss-old_base
            rng=np.random.default_rng(80000+draw);rng.normal(size=5000);u=rng.random(5000)
            p=.78+.085*(1-np.exp(-c/16))-.005*ray-.008*loss
            if self.fixture_case=='saturated_shift' and ray:p-=.012
            values[:,1]=(u<p).astype(float);self._shaped[token]=(values,cqi)
        return self._shaped[token]


def fixture(snr,case):
    if case in ('saturating','saturated_shift'):return BankView(SaturatingRawBank(snr,case),snr)
    return previous_fixture(snr,case)
