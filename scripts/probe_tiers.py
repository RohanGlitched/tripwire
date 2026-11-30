import sys, random, time
sys.path.insert(0, '.')
from tripwire import scenarios
from tripwire.baselines import random_layout
from tripwire.evaluate import Evaluator, jobs_for
if __name__ == '__main__':
    with Evaluator(workers=11) as ev:
        for tier in ('light', 'flat', 'no_roll', 'open'):
            for sp in (0.5, 0.7):
                sc = scenarios.make(1, tier, sp, 'probe')
                rng = random.Random(1)
                cands = [random_layout(sc, rng) for _ in range(150)]
                jobs = []
                for c in cands: jobs += jobs_for(c, sc, 'probe0', 2)
                t = time.time(); rs = ev.run(jobs)
                fr = [sum(r['fell'] for r in rs[2*i:2*i+2])/2 for i in range(len(cands))]
                hits = sorted(((f, [p.as_dict() for p in c]) for f, c in zip(fr, cands)), key=lambda x: -x[0])
                print(tier, sp, 'mean', round(sum(fr)/len(fr),3), 'any>0', sum(f>0 for f in fr), 'of', len(fr), round(time.time()-t), 's', flush=True)
                for f, c in hits[:3]:
                    if f > 0: print('   ', f, c)
