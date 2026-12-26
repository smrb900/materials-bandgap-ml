'''Formula-held-out, nearest-neighbor regression for public JARVIS-DFT data.'''
import argparse
from collections import Counter
from functools import reduce
from math import gcd, hypot, isfinite, sqrt
import json
import random
from statistics import median, mean, pstdev
from zipfile import ZipFile

def read_data(path):
    if str(path).endswith('.zip'):
        with ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith('.json')]
            if len(names) != 1:
                raise ValueError('Expected one JSON data file')
            return json.loads(z.read(names[0]))
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def group(elements):
    counts = Counter(elements)
    factor = reduce(gcd, counts.values())
    return tuple(sorted((e,c//factor) for e,c in counts.items()))

def prepare(rows):
    for row in rows:
        try:
            gap = float(row['optb88vdw_bandgap'])
            atoms = row['atoms']
            elements = atoms['elements']
            a,b = atoms['lattice_mat'][:2]
            cross = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
            area = hypot(*cross)
            if not isfinite(gap) or gap < 0 or not elements or area <= 0:
                continue
            counts = Counter(elements)
            fractions = {e:c/len(elements) for e,c in counts.items()}
            geometry = (area/len(elements), min(hypot(*a),hypot(*b))/max(hypot(*a),hypot(*b)),
                        abs(sum(v*w for v,w in zip(a,b)))/(hypot(*a)*hypot(*b)))
            if all(isfinite(x) for x in geometry):
                yield group(elements), fractions, geometry, gap
        except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError):
            continue

def split(rows, seed=42, fraction=.2):
    groups = sorted({r[0] for r in rows})
    if len(groups) < 2:
        raise ValueError('At least two reduced formulas required')
    random.Random(seed).shuffle(groups)
    test = set(groups[:max(1, min(len(groups)-1, round(len(groups)*fraction)))])
    return [r for r in rows if r[0] not in test], [r for r in rows if r[0] in test]

def encode(train, test):
    species = sorted(set().union(*(r[1] for r in train)))
    def feature(r):
        fractions = r[1]
        return [fractions.get(e,0.0) for e in species] + [sum(v for e,v in fractions.items() if e not in species)] + list(r[2])
    train_x = [feature(r) for r in train]
    means = [mean(col) for col in zip(*train_x)]
    scales = [pstdev(col) or 1.0 for col in zip(*train_x)]
    def scale(vector):
        return tuple((x-m)/s for x,m,s in zip(vector,means,scales))
    return [scale(x) for x in train_x], [scale(feature(r)) for r in test]

def predict(train_x, train_y, x, k=5):
    nearest = sorted(range(len(train_x)), key=lambda i: sum((a-b)**2 for a,b in zip(x,train_x[i])))[:k]
    return mean(train_y[i] for i in nearest)

def metrics(actual, predicted):
    errors = [a-p for a,p in zip(actual,predicted)]
    return mean(abs(e) for e in errors), sqrt(mean(e*e for e in errors))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    args = parser.parse_args()
    rows = list(prepare(read_data(args.dataset)))
    train,test = split(rows)
    train_x,test_x = encode(train,test)
    target,actual = [r[-1] for r in train], [r[-1] for r in test]
    predictions = [predict(train_x,target,x) for x in test_x]
    print(f'Usable structures: {len(rows)}; unique formulas: {len({r[0] for r in rows})}')
    print(f'Training/test structures: {len(train)}/{len(test)}; no shared formulas: {not ({r[0] for r in train} & {r[0] for r in test})}')
    for label,values in [('Median baseline',[median(target)]*len(test)),('5-neighbor regression',predictions)]:
        mae,rmse=metrics(actual,values)
        print(f'{label}: MAE {mae:.3f} eV; RMSE {rmse:.3f} eV')

if __name__ == '__main__':
    main()
