"""Explicit stress fixtures; these are never represented as neural measurements."""
import numpy as np
from v80_bank import SyntheticRawBank, BankView
from lab_data import digest


class StressRawBank(SyntheticRawBank):
    def __init__(self,snr=20.,case='monotone'):
        super().__init__(snr)
        if case not in ('monotone','duplicate_heavy','near_boundary','optimistic_prior'):raise ValueError('Unknown fixture case')
        self.fixture_case=case;self.sha256=digest(['v82 labelled stress fixture',snr,case]);self._stress={}

    def cell(self,context,key,draw):
        cache=(context,key,draw)
        if cache not in self._stress:
            values,cqi=super().cell(context,key,draw);values=values.copy()
            if self.fixture_case=='near_boundary':
                c=int(key.split('_')[0][1:]);values[:,0]+=.35*np.sin(c*.65)-.15
                # Near-boundary monotone classification on the same unique images.
                rng=np.random.default_rng(99100+draw);u=rng.random(len(values))
                ray=context.startswith('rayleigh');p=.73+.0030*c-.025*ray
                values[:,1]=(u<p).astype(float)
            self._stress[cache]=(values,cqi)
        return self._stress[cache]

    def prior(self,context,kind):
        p=super().prior(context,kind)
        if self.fixture_case=='optimistic_prior' and kind=='paired':
            mean=np.array(p['mean']);mean[:,:2]+=[1.5,.025];p['mean']=mean.tolist()
        return p


class StressView(BankView):
    def get(self,context,key,index,run,role,pilot_n=0):
        if self.bank.fixture_case=='duplicate_heavy' and index>=0:index=0
        return super().get(context,key,index,run,role,pilot_n)


def fixture(snr,case):return StressView(StressRawBank(snr,case),snr)
