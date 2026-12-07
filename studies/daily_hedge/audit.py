"""Independently audit the released freeze and path records. Run python audit.py.

Reconstruct the cash account from frozen weights and the recorded test seed,
then recompute the statistics from the saved path records. The checks are
independent of the training, policy, market and inference implementations.
"""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy.special import erf

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
POLICIES = ('neural', 'schedule', 'band')


def read_csv(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_text())


def check(actual, expected, label, atol=2e-9):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=atol, err_msg=label)


def empirical_tail(values, count):
    # An exact sample count avoids quantile tie or boundary ambiguities.
    return float(np.sort(values)[-count:].mean())


def fee_value(value):
    return {'fee': .001, 'zero': 0.0}.get(str(value), value)


def case(row):
    return float(fee_value(row['fee'])), row['policy']


def dense_records(rows, n, fees):
    fields = ('loss', 'gross', 'fees', 'turnover', 'max_move')
    records = {(fee, name): {f: np.full(n, np.nan) for f in fields}
               for fee in fees for name in POLICIES}
    if len(rows) != n * len(records):
        raise ValueError('Wrong number of path records')
    for row in rows:
        group = records[case(row)]
        i = int(row['path_id'])
        if not 0 <= i < n or np.isfinite(group['loss'][i]):
            raise ValueError(f'Duplicate or invalid path ID {i}')
        for field in fields:
            group[field][i] = float(row[field])
    for key, group in records.items():
        if not all(np.isfinite(values).all() for values in group.values()):
            raise ValueError(f'Missing or nonfinite observations for {key}')
        check(group['gross'] + group['fees'], group['loss'], f'net identity {key}')
        check(group['max_move'], next(iter(records.values()))['max_move'], f'path matching {key}')
    return records


def bootstrap(records, count, reps, seed):
    # Rank ONCE per policy, then take the top count by their draw multiplicities.
    # This handles repeated draw IDs, including a partial multiplicity on the ES boundary.
    n = len(next(iter(records.values()))['loss'])
    rng = np.random.default_rng(seed)
    ordered = {}
    es = {}
    for key, group in records.items():
        order = np.argsort(-group['loss'], kind='stable')
        ordered[key] = order, group['loss'][order]
        es[key] = np.empty(reps)
    for b in range(reps):
        draw = rng.integers(0, n, size=n)
        multiplicity = np.bincount(draw, minlength=n)
        for key, (order, values) in ordered.items():
            running = multiplicity[order].cumsum()
            boundary = np.searchsorted(running, count)
            times = multiplicity[order[:boundary+1]]
            times[-1] -= running[boundary] - count
            es[key][b] = np.dot(values[:boundary+1], times) / count
            if b < 3:
                check(es[key][b], empirical_tail(records[key]['loss'][draw], count), 'draw/sort agreement')
    return es


def reconstruct(config, selection, seed, records):
    """Regenerate cashflows with different array layout and independent formulae."""
    m = config['market']
    n, days = config['test_n'], m['days']
    spot0, strike, sig, dt = m['spot'], m['strike'], m['sigma'], m['dt']
    assert spot0 == strike and m['drift'] == m['rate'] == m['dividend'] == 0
    shocks = np.random.Generator(np.random.PCG64(seed)).standard_normal((n, days))
    increments = sig * math.sqrt(dt) * shocks - .5 * sig**2 * dt
    log_rel = np.column_stack([np.zeros(n), np.cumsum(increments, axis=1)])
    price = spot0 * np.exp(log_rel)
    premium = spot0 * math.erf(sig * math.sqrt(days * dt / 8))
    payoff = np.maximum(price[:,-1] - strike, 0)
    maximum = np.max(np.abs(increments), axis=1)
    saved = np.load(RESULTS/'development'/'weights.npz', allow_pickle=False)
    max_differences = {}
    for s in selection['fees'].values():
        fee = s['cost']
        theta = saved[s['weight_key']]
        wx, wt, wi, bias, out = theta[:-1].reshape(5, selection['primary_width'])
        for name in POLICIES:
            pos = np.zeros(n)
            account = np.full(n, premium)
            costs, volume = np.zeros(n), np.zeros(n)
            for day in range(days+1):
                if day == days:
                    nxt = np.zeros(n)
                else:
                    life = days - day
                    vol_time = sig * math.sqrt(dt * life)
                    scaled = log_rel[:,day] / vol_time
                    delta = (1 + erf((scaled + vol_time/2) / math.sqrt(2))) / 2
                    if name == 'schedule':
                        nxt = delta if day % s['schedule_spacing'] == 0 else pos
                    elif name == 'band':
                        nxt = np.minimum(np.minimum(1, delta+s['band_width']),
                                         np.maximum(pos, np.maximum(0, delta-s['band_width'])))
                    else:
                        inputs = np.clip(scaled, -6, 6)[:,None]*wx + (life / days)*wt + pos[:,None]*wi + bias
                        log_odds = np.tanh(inputs) @ out + theta[-1]
                        nxt = 1 / (1 + np.exp(-log_odds))
                assert np.all((nxt >= 0) & (nxt <= 1))
                shares = nxt - pos
                paid = fee * np.abs(shares * price[:,day])
                account -= shares * price[:,day] + paid
                costs += paid
                volume += np.abs(shares)
                pos = nxt
            loss = payoff - account
            group = records[fee, name]
            for field, values in [('loss',loss),('gross',loss-costs),('fees',costs),('turnover',volume),('max_move',maximum)]:
                check(group[field], values, f'cash/weight replay: {fee}, {name}, {field}')
                max_differences[field] = max(max_differences.get(field, 0), float(np.max(np.abs(values-group[field]))))
    return max_differences



def development_choices(config, selection):
    """Check the announced selection rule against every logged candidate."""
    folder = RESULTS/'development'
    fits = read_csv(folder/'fit_results.csv')
    positive = [r for r in fits if r['fee_level'] == 'fee']
    zero = [r for r in fits if r['fee_level'] == 'zero']
    widths = config['widths']
    assert len(positive) == 6 and len(zero) == 1
    medians = {}
    for width in widths:
        matching = [r for r in positive if int(r['width']) == width]
        assert sorted(int(r['init_index']) for r in matching) == [0,1,2]
        medians[width] = float(np.median([float(r['validation_es']) for r in matching]))
        check(medians[width], selection['width_medians'][str(width)], f'validation median {width}')
    chosen = min(widths, key=lambda w: (medians[w],w))
    assert chosen == selection['primary_width'] == int(zero[0]['width'])
    assert config['primary_index'] == selection['primary_init_index'] == int(zero[0]['init_index']) == 0
    primary = next(r for r in positive if int(r['width']) == chosen and int(r['init_index']) == 0)
    assert primary['init_seed'] == zero[0]['init_seed']
    candidates = read_csv(folder/'benchmark_validation.csv')
    assert len(candidates) == 2 * (len(config['bands'])+len(config['spacing']))
    for level, settings in selection['fees'].items():
        for policy, grid, field in [('schedule','spacing','schedule_spacing'),('band','bands','band_width')]:
            rows = [r for r in candidates if r['policy']==policy and r['fee_level']==level]
            assert sorted(float(r['candidate']) for r in rows) == sorted(config[grid])
            winner = min(rows, key=lambda r: (float(r['validation_es']),float(r['candidate'])))
            assert [r for r in rows if r['selected']=='True'] == [winner]
            check(settings[field], float(winner['candidate']), f'benchmark selection {level} {policy}')
    m = config['market']
    draws = np.random.default_rng(config['validation_seed']).standard_normal((config['validation_n'],m['days']))
    move = m['sigma'] * np.sqrt(m['dt']) * draws - .5 * m['sigma']**2 * m['dt']
    max_move = np.max(np.abs(move),axis=1)
    check(np.quantile(max_move,.90), selection['subgroup_cutoff'], 'validation threshold')
    with np.load(folder/'checkpoints.npz',allow_pickle=False) as stages:
        assert np.array_equal(stages['validation_ids'],np.arange(1024))
        for fit in fits:
            k = fit['weight_key']
            for label,it in [('init',0),('iter1',1),('iter10',10),('iter30',30),('final',int(fit['iterations']))]:
                assert int(stages[f'{k}_{label}_iteration']) == it
                assert stages[f'{k}_{label}_loss'].shape == (1024,)
    return dict(width_medians=medians, selected_width=chosen, fits=len(fits), benchmark_candidates=len(candidates),
                iteration_limit_stops=sum('ITERATIONS REACHED LIMIT' in row['message'] for row in fits))

def main():
    config = load(ROOT/'config.json')
    selection = load(RESULTS/'development'/'selection.json')
    development = development_choices(config, selection)
    receipt = load(RESULTS/'test_stream.json')
    seed = int(receipt['test_seed'])
    freeze = load(ROOT/'freeze.json')
    manifest = freeze['sha256']
    assert freeze['selection'] == selection and freeze['test_seed_at_freeze'] is None
    assert receipt['freeze_sha256'] == hashlib.sha256((ROOT/'freeze.json').read_bytes()).hexdigest()
    assert datetime.fromisoformat(freeze['recorded_utc']) < datetime.fromisoformat(receipt['issued_utc'])
    for path, expected in manifest.items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Freeze mismatch: {path}')
    n = config['test_n']
    assert n == 20_000 and config['bootstrap_n'] == 2_000
    count = n // 20
    records = dense_records(read_csv(RESULTS/'path_records.csv.gz'), n, config['fees'])
    replay_error = reconstruct(config, selection, seed, records)
    boot = bootstrap(records, count, config['bootstrap_n'], config['bootstrap_seed'])
    published_boot = np.load(RESULTS/'bootstrap_es.npy',allow_pickle=False)
    boot_order = [(f,p) for f in config['fees'] for p in POLICIES]
    check(np.column_stack([boot[k] for k in boot_order]), published_boot, 'all 12,000 bootstrap ES values')
    overlap = read_csv(RESULTS/'tail_overlap.csv')
    assert {case(r) for r in overlap} == set(records) and len(overlap) == len(records)
    for row in overlap:
        fee, name = case(row)
        group = records[fee,name]
        ids = np.argsort(-group['loss'],kind='stable')[:count]
        schedule_ids = np.argsort(-records[fee,'schedule']['loss'],kind='stable')[:count]
        assert int(row['own_tail_n']) == count
        assert int(row['overlap_schedule']) == len(np.intersect1d(ids,schedule_ids))
        assert int(row['large_in_own_tail']) == (group['max_move'][ids] > selection['subgroup_cutoff']).sum()
    point = {}
    summary = read_csv(RESULTS/'summary.csv')
    assert {case(row) for row in summary} == set(records) and len(summary) == len(records)
    for row in summary:
        key = case(row)
        data = records[key]
        point[key] = empirical_tail(data['loss'], count)
        values = dict(es=point[key], var=np.quantile(data['loss'], .95), mean_loss=data['loss'].mean(),
                      gross=data['gross'].mean(), fees=data['fees'].mean(), turnover=data['turnover'].mean())
        for field, value in values.items():
            check(float(row[field]), value, f'{key}: summary {field}')
    contrasts = []
    expected = {(f,p) for f in config['fees'] for p in ('schedule','band')}
    table = read_csv(RESULTS/'contrasts.csv')
    assert {(float(fee_value(r['fee'])),r['comparator']) for r in table} == expected and len(table) == len(expected)
    for row in table:
        fee, comp = float(fee_value(row['fee'])), row['comparator']
        a, b = (fee,'neural'), (fee,comp)
        lo, hi = np.percentile(boot[a]-boot[b], [2.5, 97.5], method='linear')
        d = point[a]-point[b]
        check([float(row[f]) for f in ('difference','lo','hi')], [d,lo,hi], f'contrast {comp} at {fee}')
        contrasts.append(dict(fee=fee, comparator=comp, difference=d, lo=lo, hi=hi))
    counts = {}
    groups = read_csv(RESULTS/'groups.csv')
    checked = set()
    for row in groups:
        key = case(row)
        reference = records[key[0], 'schedule']
        large = reference['max_move'] > selection['subgroup_cutoff']
        masks = dict(large=large, other=~large,
                     schedule_tail=np.argsort(-reference['loss'],kind='stable')[:count])
        label = row['group']
        mask = masks[label]
        data = records[key]
        num = len(data['loss'][mask])
        assert int(row['n']) == num
        counts[label] = num
        for field in ('gross','fees','mean_loss','turnover'):
            check(float(row[field]), data['loss' if field=='mean_loss' else field][mask].mean(), f'{key}: group {label} {field}')
        checked.add((key, label))
    assert len(checked) == len(groups) == len(records)*3
    result = dict(paths=n, policy_case_records=n*len(records), own_tail_count=count, bootstrap_resamples=config['bootstrap_n'],
                  own_tail_es=[dict(fee=f,policy=p,es=v) for (f,p),v in point.items()], contrasts=contrasts,
                  group_counts=counts, max_absolute_path_replay_errors=replay_error, verified_freeze_entries=len(manifest), development=development)
    (RESULTS/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
