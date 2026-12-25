"""Read-only StratoQ v5 reward audit, Python 3.10+, standard library only.

Keep this file outside the project to avoid changing its source fingerprint.
python audit_stratoq_rewards.py ./StratoQ/results_offline_guided --episode 5139
python audit_stratoq_rewards.py /path/to/run/stratoq/training --last 1000
Replays recorded decisions, without invoking a solver, loading weights or training.
Requires original slot CSVs and the default win bonus 1, loss penalty .5, scale 100.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

def folder(path):
    if (path/'episodes.csv').is_file():
        return path
    if (path/'stratoq/training/episodes.csv').is_file():
        return path/'stratoq/training'
    stage = path/'training' if (path/'training').is_dir() else path
    if (stage/'in-progress/stratoq/training/episodes.csv').is_file():
        return stage/'in-progress/stratoq/training'
    if (stage/'latest.json').is_file():
        return stage/json.loads((stage/'latest.json').read_text())['current']/'stratoq/training'
    raise ValueError("Supply the results root or the directory containing episodes.csv.")

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def audit(root,row):
    name=row['slot_file']
    if not name:
        raise ValueError("Slot traces were disabled for this run.")
    tr=rows(root/name)
    n=int(row['slots'])
    if [int(x['slot']) for x in tr]!=list(range(n)) or n==0:
        raise ValueError(f"Incomplete trace in {name}")
    def total(field):
        return math.fsum(float(x[field]) for x in tr)
    for field,col in [('stratoq_bits','served_keys'),('scarq_bits','scarq_reference_keys'),
                      ('mcrq_mean_bits','mcrq_reference_keys'),('requested_bits','requested_keys'),
                      ('reward','reward')]:
        if not math.isclose(total(field),float(row[col]),rel_tol=1e-8,abs_tol=1e-5):
            raise ValueError(f"Inconsistent {field} in {name}")
    demand=total('requested_bits')
    if demand<=0:
        return None
    gap=100*(total('stratoq_bits')-max(total('scarq_bits'),total('mcrq_mean_bits')))/demand
    switch=flat=bonus=penalty=extra=0.
    for slot in tr:
        d,a,s,m=(float(slot[k]) for k in ('requested_bits','stratoq_bits','scarq_bits','mcrq_mean_bits'))
        if d<=0:
            continue
        delta=(a-max(s,m))/d
        win=max(0.,min(1.,delta))
        switch+=100*(a-max(s,m))/demand
        flat+=100*delta/n
        bonus+=100*win*(1-win)/n
        penalty+=50*max(0.,(min(s,m)-a)/d)/n
        # Increase the positive-branch exponent from 2 to 2.5.
        extra+=100*((1-win)**2-(1-win)**2.5)/n
    reward=total('reward')
    # The saved slot totals omit the tiny epsilon in the per-pair denominator.
    if not math.isclose(flat+bonus-penalty,reward,abs_tol=1e-4):
        raise ValueError(f"{name} does not reproduce the default formula. Check settings and traces.")
    return dict(ep=int(row['episode']),t=row['topology'],gap=gap,switch=switch-gap,
                weighting=flat-switch,bonus=bonus,penalty=-penalty,current=reward,
                stronger=reward+extra,milder=reward+penalty/2)

def show(group,title):
    eps=1e-7
    wins=[r for r in group if r['gap']>eps]
    losses=[r for r in group if r['gap']<-eps]
    print(f"\n{title}  |  {len(group)} cases, {len(wins)} whole-day wins, {len(losses)} losses")
    for key,name in [('current','Current'),('stronger','Win exponent 2.5'),('milder','Loss penalty 0.25')]:
        rejected=sum(r[key]<-eps for r in wins)
        rewarded=sum(r[key]>eps for r in losses)
        error=mean(abs(r[key]-r['gap']) for r in group)
        print(f"{name:18}  wins scored negative {rejected:4}   losses scored positive {rewarded:4}   mean |score - gap| {error:.3f}")
    print("Fixed actions only. A change in score cannot establish a change in learned service.")

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root',type=Path)
    ap.add_argument('--last',type=int,default=1000,help='Number of latest training episodes')
    ap.add_argument('--episode',type=int,help='Also decompose one specified training episode')
    args=ap.parse_args()
    if args.last<1:
        ap.error('--last must be positive')
    root=folder(args.root)
    print("Training directory",root)
    train=rows(root/'episodes.csv')
    if not train:
        ap.error("The directory has no completed training episodes.")
    for source,subset in [('Training',train[-args.last:]),('Frozen',rows(root/'frozen.csv'))]:
        data=[r for row in subset if (r:=audit(root,row)) is not None]
        if not data:
            continue
        show(data,source)
        for t in sorted(set(r['t'] for r in data)):
            show([r for r in data if r['t']==t],source+' T'+t)
    if args.episode is not None:
        row=next((r for r in train if int(r['episode'])==args.episode),None)
        if row is None:
            ap.error("Episode missing from selected training run.")
        r=audit(root,row)
        if not r:
            ap.error("No positive demand in this episode.")
        print(f"\nEpisode {r['ep']}  T{r['t']}  |  contributions to the score")
        for key,label in [('gap','Whole-day gap in pp'),('switch','Best reference chosen anew each slot'),
                          ('weighting','Equal slot weights vs demand weights'),('bonus','Win bonus'),
                          ('penalty','Extra penalty below both')]:
            print(f"{label:40} {r[key]:+10.4f}")
        print(f"Recorded total {r['current']:+.4f}   Win exponent 2.5 {r['stronger']:+.4f}   Loss penalty 0.25 {r['milder']:+.4f}")

if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,KeyError) as e:
        raise SystemExit(f"Cannot audit saved traces. {e}") from e
