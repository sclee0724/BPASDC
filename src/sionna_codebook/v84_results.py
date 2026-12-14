"""Independent trace-accounting checks and complete case tables, including failures."""
import collections
import csv
import json
from pathlib import Path
import statistics as st
import zipfile
from v76_io import read,write
from v80_common import csvout

def truth(x):return x in (True,'True','true','1',1)

def base_audit(root):
    root=Path(root);errors=[];flat=[];checked=0
    for role in ('dev_fit','dev_check','confirm'):
        for path in sorted((root/role/'traces').glob('*/summary.json')):
            s=read(path)
            if s['status']!='completed':
                flat.append(dict(trace_id=s['trace_id'],role=role,accuracy=s['thresholds'][1],policy=s['exploration']['name'],
                    scenario=s['scenario'],method=s['method'],replicate=s['replicate'],status=s['status'],rounds=0))
                continue
            with path.with_name('rounds.csv').open(encoding='utf-8-sig',newline='') as f:rr=list(csv.DictReader(f))
            def error(message):errors.append(dict(trace_id=s['trace_id'],error=message))
            if len(rr)!=s['rounds']:error('round count')
            p,a,d=s['thresholds'];n_bad=0;probes=0;duplicates=0
            tokens=set();phase_tail_probes=0;start=0
            for n,context in s['schedule']:
                tail=rr[start+max(0,n-40):start+n]
                phase_tail_probes+=sum('safe_expander' in r['reason'] or 'safe_minimizer' in r['reason'] for r in tail)
                start+=n
            for i,r in enumerate(rr):
                checked+=1
                if int(r['round'])!=i+1:error('round order')
                bad=(float(r['psnr_db'])<p,float(r['accuracy'])<a,float(r['latency_ms'])>d)
                if tuple(truth(r[k]) for k in ('psnr_violation','accuracy_violation','latency_violation'))!=bad:error('metric violation flags')
                n_bad+=any(bad)
                if abs(float(r['query_r'])-int(r['action'].split('_')[0][1:])/96)>1e-12:error('query cost')
                if not truth(r['selected_conditional_safe']):error('chosen action outside conditional safe set')
                probe='safe_expander' in r['reason'] or 'safe_minimizer' in r['reason']
                probes+=probe;duplicates+=probe and not truth(r['new_gp_evidence'])
                if truth(r['reset_before_action']):tokens=set()
                token=r['measurement_token']
                if token in tokens and truth(r['new_gp_evidence']):error('duplicate evidence counted fresh')
                tokens.add(token)
                if truth(r['gp_resolution_claim']) and int(r['optimistic_lower_rate_candidates'])!=0:error('false GP resolution claim')
                if truth(r.get('progress_pause_active',False)) and r['exploration_state']!='EVIDENCE_PAUSE':error('progress pause label')
            if n_bad!=s['violations'] or probes!=s['exploration_attempts'] or duplicates!=s['duplicate_exploration_attempts']:error('summary totals')
            if abs(st.mean(float(r['query_r']) for r in rr)-s['mean_query_r'])>1e-12:error('summary average cost')
            g=s['recommendation']
            if role=='confirm':
                cert=g.get('certificate')
                if cert is None or not g.get('audit_accessed') or g.get('audit_queries')!=1:error('one-shot final audit missing')
                if cert and g['status'].startswith('certified') and not cert['passed']:error('failed certificate published')
                if g.get('alternative_candidate_after_audit'):error('post-audit candidate selection')
            flat.append(dict(trace_id=s['trace_id'],role=role,accuracy=a,policy=s['exploration']['name'],scenario=s['scenario'],method=s['method'],
                replicate=s['replicate'],status=s['status'],rounds=len(rr),violations=n_bad,mean_query_r=s['mean_query_r'],
                probes=probes,duplicate_probes=duplicates,phase_tail_probes=phase_tail_probes,
                unique_observations=s['unique_observations'],paused_rounds=s['paused_rounds'],gp_resolved_rounds=s['gp_resolved_rounds'],
                final_c=96*s['final_r'],proposal_c=96*s['proposal']['r'],terminal_stable=s['terminal_stable'],
                recommendation_status=s['recommendation_status'],alarms=s['alarms'],resets=s['resets']))
    groups=collections.defaultdict(list)
    for r in flat:groups[(r['role'],r['accuracy'],r['policy'],r['scenario'],r['method'])].append(r)
    grouped=[]
    for (role,a,policy,scenario,method),all_rows in sorted(groups.items()):
        rr=[r for r in all_rows if r['status']=='completed']
        grouped.append(dict(role=role,accuracy=a,policy=policy,scenario=scenario,method=method,cases=len(all_rows),completed=len(rr),
            rounds=sum(r['rounds'] for r in rr),violations=sum(r['violations'] for r in rr),
            mean_query_r=st.mean(r['mean_query_r'] for r in rr) if rr else None,
            probes=sum(r['probes'] for r in rr),duplicate_probes=sum(r['duplicate_probes'] for r in rr),
            phase_tail_probes=sum(r['phase_tail_probes'] for r in rr),paused_rounds=sum(r['paused_rounds'] for r in rr),
            final_c=[r['final_c'] for r in sorted(rr,key=lambda v:v['replicate'])],
            proposal_c=[r['proposal_c'] for r in sorted(rr,key=lambda v:v['replicate'])],
            statuses=dict(collections.Counter(r['recommendation_status'] for r in rr))))
    bases={(r['role'],r['accuracy'],r['scenario'],r['method'],r['replicate']):r for r in flat if r['policy']=='A_periodic'}
    paired=[]
    for r in flat:
        b=bases[(r['role'],r['accuracy'],r['scenario'],r['method'],r['replicate'])]
        if r['policy']=='A_periodic' or r['status']!='completed' or b['status']!='completed':continue
        paired.append(dict(role=r['role'],accuracy=r['accuracy'],scenario=r['scenario'],method=r['method'],replicate=r['replicate'],policy=r['policy'],
            mean_r_delta=r['mean_query_r']-b['mean_query_r'],probe_delta=r['probes']-b['probes'],duplicate_delta=r['duplicate_probes']-b['duplicate_probes'],
            tail_probe_delta=r['phase_tail_probes']-b['phase_tail_probes'],violation_delta=r['violations']-b['violations'],
            final_c_delta=r['final_c']-b['final_c'],proposal_c_delta=r['proposal_c']-b['proposal_c'],
            baseline_status=b['recommendation_status'],recommendation_status=r['recommendation_status']))
    csvout(flat,root/'case_results.csv');csvout(grouped,root/'case_groups.csv');csvout(paired,root/'paired_cases.csv')
    write(grouped,root/'case_groups.json')
    out=dict(errors=errors,checked_rounds=checked,trace_count=len(flat),completed=sum(r['status']=='completed' for r in flat),
        guard_infeasible=sum(r['status']=='guard_infeasible' for r in flat),
        source_kind=read(root/'settings.json')['source_kind'],neural_training=False,scope='accounting and safety-flag checks; not proof of GP calibration')
    write(out,root/'audit_v84_base.json')
    if errors:raise RuntimeError('V84 accounting audit failed: '+str(errors[:3]))
    print('V84_AUDIT',dict(checked_rounds=checked,errors=len(errors)),flush=True)
    return out


def audit(root):
    from v79_detector import detection_metrics
    root=Path(root);base=base_audit(root);errors=[];details=[];phases=[]
    for role in ('dev_fit','dev_check','confirm'):
        for path in sorted((root/role/'traces').glob('*/summary.json')):
            s=read(path)
            if s['status']!='completed':continue
            with path.with_name('rounds.csv').open(encoding='utf-8-sig',newline='') as f:rr=list(csv.DictReader(f))
            event=s['exploration'].get('case_study_version')==84
            if event:
                for r in rr:
                    if r['reason'].startswith('review_') or truth(r['periodic_review_enabled']):errors.append([s['trace_id'],'timed review in event policy'])
                    if 'safe_expander' in r['reason'] or 'safe_minimizer' in r['reason']:
                        if s['exploration']['value_gate'] and float(r['information_score'])+1e-12<s['exploration']['min_information']:
                            errors.append([s['trace_id'],'query below declared information gate'])
                if s['method']=='no_reset' and s['resets']:errors.append([s['trace_id'],'no-reset erased model'])
                for n in s['resets']:
                    if n<2 or not truth(rr[n-2]['reset_next_round']):errors.append([s['trace_id'],'noncausal reset'])
            detector=detection_metrics(s['alarms'],s['schedule'])
            regret=[max(0.,float(r['incumbent_r'])-float(r['reference_r'])) for r in rr if r['reference_r'] not in ('','None') and truth(r['incumbent_grid_certified'])]
            last_start=sum(n for n,_ in s['schedule'][:-1])
            final_rows=rr[last_start:];near=[r for r in final_rows if r['certified_gap'] not in ('','None') and float(r['certified_gap'])<=1/96+1e-12]
            details.append(dict(trace_id=s['trace_id'],role=role,accuracy=s['thresholds'][1],policy=s['exploration']['name'],
                scenario=s['scenario'],method=s['method'],replicate=s['replicate'],rounds=len(rr),
                event_driven=event,mean_query_r=s['mean_query_r'],violations=s['violations'],
                query_cost_sum=sum(float(r['query_r']) for r in rr),
                excess_query_cost_sum=sum(max(0.,float(r['query_r'])-float(r['incumbent_r_before_action'])) for r in rr),
                probes=s['exploration_attempts'],duplicate_probes=s['duplicate_exploration_attempts'],
                large_jumps=sum(float(r['query_r'])-float(r['incumbent_r_before_action'])>6/96+1e-12 for r in rr),
                conditional_certified_regret_mean=st.mean(regret) if regret else None,
                final_phase_near_certified_fraction=len(near)/len(final_rows),
                first_changed_exposure_violations=s['first_changed_exposure_violations'],later_violations=s['later_violations'],
                terminal_stable=s['terminal_stable'],final_c=96*s['final_r'],proposal_c=96*s['proposal']['r'],
                audit_passed=s['recommendation_status'].startswith('certified'),
                alarms=s['alarms'],resets=s['resets'],matched_delays=detector['matched_delays'],
                missed_changes=detector['missed_changes'] if s['method']=='detected_reset' else None,
                unmatched_alarms=detector['unmatched_alarms'],resume_events=s.get('resume_events',[])))
            for phase in s['phases']:phases.append(dict(trace_id=s['trace_id'],role=role,accuracy=s['thresholds'][1],policy=s['exploration']['name'],scenario=s['scenario'],method=s['method'],replicate=s['replicate'],**phase))
    csvout(details,root/'event_metrics.csv');csvout(phases,root/'phase_metrics.csv')
    write(details,root/'event_metrics.json')
    out=dict(base,errors=base['errors']+errors,event_specific_checks=True,
        uncertainty_scope='empirical GP and heuristic stop; no formal safety or global optimality proof')
    write(out,root/'audit_v84.json')
    if errors:raise RuntimeError('V84 event audit failed: '+str(errors[:3]))
    lines=['V84 결과 읽기',
        '아래는 저장된 실제/합성 bank의 제어기 비교다. settings.json의 synthetic/source_kind를 먼저 확인.',
        'HOLD는 현재 정보/비용에서 탐색을 멈춘 상태이며 전역 최적성 증명이 아니다.',
        'no-reset에서 품질 미달 뒤 watchdog으로 큰 R이 반복되면 시간 기반 탐색과 구분할 것.',
        'reset 이후 guard 이동과 검출기 오경보도 별도로 확인할 것.',
        'case_groups.csv는 같은 조건의 반복별 평균 query R과 반복 합계 probe/위반을 기록.',
        'event_metrics.csv의 matched_delays/missed_changes/unmatched_alarms는 평가 전용이다.',
        'conditional_certified_regret_mean은 인증된 incumbent 구간만의 값이다. 안전하지 않은 구간을',
        '0 regret로 해석하지 말고 final_phase_near_certified_fraction, 위반 수와 함께 볼 것.',
        '원본 bank의 반복 replay는 독립 재학습/새 채널 측정이 아니다.']
    lock=root/'case_selection_lock.json'
    if lock.exists():
        for s in read(lock)['selected']:lines.append(f"DEV 선택: accuracy={s['accuracy']}, policy={s['policy']}, qualified={s['qualified']}, reason={s['reason']}")
    lines+=['','선이 덜 튀어도 최종 R/안전성/변화 후 회복이 나빠지면 개선으로 판정하지 않는다.',
        '고정 임계값과 같은 seed의 A/B/C/D/E 결과를 모두 비교하고 확인 실험에서 승자를 골라 재검증한 것으로 주장하지 않는다.']
    (root/'RESULTS_README_KO.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return out


def measurement_curves(bank,root):
    """Posthoc frozen transceiver curves; never provided to the policy or DEV selection."""
    import numpy as np
    values=[]
    for ctx in bank.contexts:
        for arm in bank.actions:
            sample=bank.average(ctx,arm['key'],'confirm');v=sample['values'];mean=v.mean(0)
            se=v.std(0,ddof=1)/np.sqrt(len(v))
            values.append(dict(context=ctx,action=arm['key'],mode=arm['mode'],c=arm['c'],r=arm['c']/96,
                psnr_db=float(mean[0]),accuracy=float(mean[1]),psnr_image_sem=float(se[0]),accuracy_image_sem=float(se[1]),
                latency_ms=float(sample['latency']),images=len(v),saved_channel_draws=bank.draws,
                scope='posthoc confirm cohort; averaged cached draws, fixed trained model'))
    csvout(values,Path(root)/'transceiver_fixed_bank_curves.csv')


def render(root):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);figs=root/'figures';figs.mkdir(exist_ok=True)
    settings=read(root/'settings.json');metrics=read(root/'event_metrics.json')
    records=[]
    for p in sorted((root/'confirm/traces').glob('*/summary.json')):
        s=read(p)
        if s['status']!='completed':continue
        with p.with_name('rounds.csv').open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
        records.append((s,rr,p))
    if not records:return
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,'svg.fonttype':'path'})
    colors={'A':'#2873a6','B':'#8998a2','C':'#369b83','D':'#8b58a5','E':'#db741c'}
    label='SYNTHETIC ENGINEERING ONLY' if settings['synthetic'] else 'FROZEN NEURAL BANK REPLAY; no retraining or new GPU forwards'
    def finish(fig,name):
        fig.text(.5,.012,label+' | all failures retained; posthoc grid excluded from policy',ha='center',fontsize=8)
        for ext in ('png','svg'):fig.savefig(figs/(name+'.'+ext),dpi=165,bbox_inches='tight')
        plt.close(fig)
    def phases(ax,s):
        clock=0
        for n,ctx in s['schedule']:
            if clock:ax.axvline(clock+.5,color='#777777',ls=':',lw=.8)
            clock+=n
    def bands(ax,values,color):
        y=np.array(values,float)
        ax.plot(np.median(y,axis=0),color=color,lw=1.5)
    for a in sorted({s['thresholds'][1] for s,_,_ in records}):
        # All policies, all repetitions. Mean+min/max distinguish across-run variability from confidence.
        gg=[g for g in read(root/'case_groups.json') if g['role']=='confirm' and g['accuracy']==a]
        scenarios=sorted({g['scenario'] for g in gg});names=sorted({g['policy'] for g in gg})
        fig,axes=plt.subplots(len(scenarios),3,figsize=(12.4,2.35*len(scenarios)),squeeze=False)
        for row,sc in enumerate(scenarios):
            preferred='detected_reset' if any(g['method']=='detected_reset' and g['scenario']==sc for g in gg) else gg[0]['method']
            for col,key in enumerate(('mean_query_r','probes','violations')):
                vals=[next((g[key] for g in gg if g['scenario']==sc and g['method']==preferred and g['policy']==name),np.nan) for name in names]
                axes[row,col].bar(range(len(names)),vals,color=[colors[n[0]] for n in names])
                axes[row,col].set_xticks(range(len(names)),[n[0] for n in names]);axes[row,col].set_title(sc+' / '+preferred+' / '+key,fontsize=9)
        fig.suptitle(f'Acc {a*100:g}%: prespecified cases; probe/violation totals across repetitions',fontsize=13)
        fig.subplots_adjust(top=.96,bottom=.06,hspace=.53,wspace=.3)
        finish(fig,f'01_cases_A{a*100:g}')
        for sc in scenarios:
            if not sc.startswith('stationary'):continue
            fig,axes=plt.subplots(5,1,figsize=(12,10),sharex=True)
            for s,rr,_ in records:
                if s['thresholds'][1]!=a or s['scenario']!=sc or s['method']!='no_reset' or s['replicate']!=0:continue
                color=colors[s['exploration']['name'][0]];x=[int(r['round']) for r in rr]
                for ax,key in zip(axes,('query_r','incumbent_r','psnr_db','accuracy','safe_count')):
                    ax.plot(x,[float(r[key]) for r in rr],color=color,lw=1.1,label=s['exploration']['name'])
            for ax,y in zip(axes,('Actual query R','Incumbent R','Query PSNR (dB)','Query accuracy','GP conditional safe count')):ax.set_ylabel(y)
            axes[0].legend(fontsize=8,ncol=3);axes[2].axhline(settings['args']['psnr'],color='#ad3333',ls='--');axes[3].axhline(a,color='#ad3333',ls='--')
            axes[-1].set_xlabel('Controller round (replicate 0, same run for every metric)')
            fig.suptitle(f'{sc}: optimization and stopping / Acc {a*100:g}%')
            fig.subplots_adjust(top=.94,bottom=.07,hspace=.2);finish(fig,f'02_{sc}_A{a*100:g}')
        for policy in names:
            for sc in ('awgn_to_rayleigh','channel_roundtrip','early_channel_shift','late_shift_after_pause'):
                selected=[(s,rr) for s,rr,_ in records if s['thresholds'][1]==a and s['scenario']==sc and s['exploration']['name']==policy and s['replicate']==0]
                if not selected:continue
                fig,axes=plt.subplots(5,1,figsize=(12,10.2),sharex=True)
                for s,rr in selected:
                    color={'no_reset':'#2873a6','declared_reset':'#a896ab','detected_reset':'#db741c'}[s['method']]
                    x=[int(r['round']) for r in rr]
                    for ax,key in zip(axes,('query_r','incumbent_r','psnr_db','accuracy','safe_count')):
                        ax.plot(x,[float(r[key]) for r in rr],color=color,lw=1.1,label=s['method'])
                    for alarm in s['alarms']:axes[0].axvline(alarm,color=color,alpha=.4,lw=.7)
                for ax,y in zip(axes,('Actual query R','Incumbent R','Query PSNR (dB)','Query accuracy','GP conditional safe count')):
                    ax.set_ylabel(y);phases(ax,selected[0][0])
                rr=selected[0][1];axes[1].plot([int(r['round']) for r in rr],[float(r['reference_r']) if r['reference_r'] else np.nan for r in rr],color='black',ls='--',lw=1,label='Posthoc grid R*')
                axes[0].legend(ncol=3);axes[1].legend(fontsize=8);axes[2].axhline(settings['args']['psnr'],color='#ad3333',ls='--');axes[3].axhline(a,color='#ad3333',ls='--')
                axes[-1].set_xlabel('Controller round; vertical dotted lines = true changes for scoring only')
                fig.suptitle(f'{policy} / {sc} / Acc {a*100:g}% / replicate 0')
                fig.subplots_adjust(top=.94,bottom=.07,hspace=.2);finish(fig,f'03_{policy[0]}_{sc}_A{a*100:g}')
        # Replicate variability summary for the main three stationary/shift scenarios.
        fig,axes=plt.subplots(2,3,figsize=(12,7))
        for col,sc in enumerate(('stationary_rayleigh','awgn_to_rayleigh','channel_roundtrip')):
            for row,field in enumerate(('mean_query_r','final_c')):
                for offset,method in enumerate(('no_reset','declared_reset','detected_reset')):
                    means=[];lo=[];hi=[]
                    for name in names:
                        vv=[v[field] for v in metrics if v['role']=='confirm' and v['accuracy']==a and v['scenario']==sc and v['policy']==name and v['method']==method]
                        means.append(st.mean(vv) if vv else np.nan);lo.append(min(vv) if vv else np.nan);hi.append(max(vv) if vv else np.nan)
                    means=np.array(means);x=np.arange(len(names))+(offset-1)*.17
                    axes[row,col].errorbar(x,means,yerr=[means-np.array(lo),np.array(hi)-means],marker='o',ls='none',capsize=2,label=method)
                axes[row,col].set_xticks(range(len(names)),[n[0] for n in names]);axes[row,col].set_title(sc+' / '+field)
        axes[0,0].legend(fontsize=7);fig.suptitle(f'Acc {a*100:g}%: means and repetition min-max; not confidence intervals')
        fig.subplots_adjust(top=.9,bottom=.11,hspace=.3,wspace=.3);finish(fig,f'04_repetitions_A{a*100:g}')
        # A representative recorded posterior sequence, without changing selection to obtain a prettier trace.
        choice=next(((s,p) for s,rr,p in records if s['thresholds'][1]==a and s['scenario']=='awgn_to_rayleigh' and s['method']=='detected_reset' and s['replicate']==0 and s['exploration']['name'].startswith('E_')),None)
        if choice and choice[1].with_name('posterior_snapshots.json').exists():
            snapshots=read(choice[1].with_name('posterior_snapshots.json'))
            pick=[snapshots[0],snapshots[len(snapshots)//3],snapshots[2*len(snapshots)//3],snapshots[-1]]
            fig,axes=plt.subplots(4,2,figsize=(12,10))
            for row,snap in enumerate(pick):
                ids=[i for i,k in enumerate(snap['keys']) if k.endswith('_quality')];xx=[int(snap['keys'][i].split('_')[0][1:])/96 for i in ids]
                for m,ax in enumerate(axes[row]):
                    mu=np.array(snap['mean'])[ids,m];lo=np.array(snap['lower'])[ids,m];hi=np.array(snap['upper'])[ids,m]
                    ax.plot(xx,mu,color='#2873a6');ax.fill_between(xx,lo,hi,color='#2873a6',alpha=.17)
                    target=settings['args']['psnr'] if m==0 else a;ax.axhline(target,color='#ad3333',ls='--')
                    safe=np.array(snap['safe'])[ids];ax.scatter(np.array(xx)[safe],lo[safe],s=9,color='#248466',label='conditional safe')
                    ax.set_title(f"Round {snap['round']} / quality mode / "+('PSNR' if m==0 else 'Accuracy'));ax.set_xlabel('R = c/96')
            fig.suptitle(f'E event-local GP sequence / Acc {a*100:g}% / after observations')
            fig.subplots_adjust(top=.93,bottom=.08,hspace=.45);finish(fig,f'05_gp_sequence_A{a*100:g}')
    curve=root/'transceiver_fixed_bank_curves.csv'
    if curve.exists():
        with curve.open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
        contexts=sorted({r['context'] for r in rr});fig,axes=plt.subplots(2,len(contexts),figsize=(12,7),squeeze=False)
        for col,ctx in enumerate(contexts):
            for mode in ('quality','balanced','slim'):
                sub=sorted((r for r in rr if r['context']==ctx and r['mode']==mode),key=lambda r:int(r['c']))
                for row,key in enumerate(('psnr_db','accuracy')):axes[row,col].plot([float(r['r']) for r in sub],[float(r[key]) for r in sub],label=mode)
            for row in range(2):axes[row,col].set_title(ctx+' / '+('PSNR (dB)' if row==0 else 'Accuracy'));axes[row,col].set_xlabel('R = c/96');axes[row,col].legend()
        fig.suptitle('Fixed slimmable transceiver: posthoc validation-bank curves at constant nominal SNR')
        fig.subplots_adjust(top=.9,bottom=.1,hspace=.35);finish(fig,'06_fixed_transceiver')


def diagnostics(root):
    root=Path(root);target=root/'v84_diagnostics.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p==target or p.name in ('.run.lock','partial.json') or p.suffix in ('.npz','.pt','.pth','.pyc','.zip'):continue
            z.write(p,p.relative_to(root))
    print('V84_DIAGNOSTICS',target,flush=True)
