import sys, time, json
sys.path.insert(0, '.')
from tripwire import scenarios
from tripwire.evaluate import Evaluator, jobs_for
if __name__ == '__main__':
    t = time.time()
    out = {}
    with Evaluator(workers=11) as ev:
        for sp in scenarios.SPEEDS:
            sc = scenarios.make(0, 'open', sp, 'check')
            rs = ev.run(jobs_for([], sc, 'empty', 20))
            out[sp] = dict(falls=sum(r['fell'] for r in rs), n=20, mean_dist=round(sum(r['distance'] for r in rs)/20, 2), duration=sc.duration)
            print(sp, out[sp], round(time.time()-t, 1), flush=True)
    json.dump(out, open('docs/empty_floor.json', 'w'), indent=1)
