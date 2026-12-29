from pathlib import Path
import csv, io, math, zipfile
from collections import Counter

root = Path(__file__).resolve().parent / 'runs/anatomy-100m'
out = root.parents[2] / 'anatomy-export'
out.mkdir(exist_ok=True)

def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

def key(r):
    return int(r['m1']), int(r['m2']), int(r['seed'])

def table(rows):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()

runs = read('per_seed.csv')
assert len(runs)==len(set(map(key,runs)))==3418
assert set(map(key,runs))==set(map(key,read('candidates.csv')))
for r in runs:
    assert r['t']=='100000000' and r['tail']=='100000' and float(r['actual_monopoly_share'])==1
    passed = all(1-1e-4<float(r[f'gamma{i}_greedy'])<1+1e-4 for i in (1,2))
    assert str(passed).lower()==r['is_nash_strict_greedy']
good = [r for r in runs if r['is_nash_strict_greedy']=='true']
assert good==read('qualified.csv')
counts, kept = [Counter(r['m2'] for r in data) for data in (runs,good)]
summary = [dict(m1=1,m2=m,total=1000,constant_monopoly=counts[m],strict_nash_and_monopoly=kept[m],monopoly_failed_nash=counts[m]-kept[m]) for m in sorted(counts)]
(out/'summary.csv').write_bytes(table(summary))
(out/'mapping.csv').write_bytes(table(good))
notes = """Anatomy of collusion – końcowe macierze Q

Każdy wiersz mapping.csv odpowiada jednej symulacji identyfikowanej przez (m1, m2, seed).
Kolumny Q1 i Q2 zawierają względne ścieżki do macierzy firmy 1 i 2 po rozpakowaniu ZIP.
Są to wartości po 100 000 000 okresów wspólnej nauki, przed testem Nasha.
W każdym z ostatnich 100 000 okresów obie ceny wynosiły 3/6.
Dla obu firm 0.9999 < gamma_i < 1.0001 (kolumny gamma1_greedy i gamma2_greedy).
summary.csv podaje wyniki selekcji z 1000 przebiegów na konfigurację w całym badanym panelu (1,1)–(1,5).
W paczkach częściowych mapping.csv obejmuje wyłącznie zawarte w nich macierze.

Pliki CSV mają separator przecinkowy i kropkę dziesiętną.
Macierz firmy o pamięci m ma 5^m wierszy danych i 5 kolumn a0,...,a4 dla cen 0/6,...,4/6.
Numer wiersza od zera, bez nagłówka, zapisany w systemie piątkowym na m cyfrach
(z zerami z lewej), koduje historię od najnowszej do najstarszej decyzji.
Pierwsza cyfra to ostatnia cena rywala, druga to własna ostatnia cena itd.
Przykład dla m=2: wiersz 17 = 32 w bazie 5, czyli rywal 3/6, własna cena 2/6.
"""
def pack(name, rows, check):
    path = out/(name+'.zip')
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.writestr('README.txt',notes)
        z.writestr('summary.csv',table(summary))
        z.writestr('mapping.csv',table(rows))
        for r in rows:
            for i in (1,2):
                p=r[f'Q{i}']
                a,b,s=key(r)
                assert p==f'm1-{a}_m2-{b}/seed-{s:04}/Q{i}_seed_{s}.csv'
                data=(root/p).read_bytes()
                if check:
                    header,*values=data.splitlines()
                    assert header==b'a0,a1,a2,a3,a4' and len(values)==5**int(r[f'm{i}'])
                    for line in values:
                        cells=line.split(b',')
                        assert len(cells)==5 and all(map(math.isfinite,map(float,cells)))
                z.writestr(p,data)
    with zipfile.ZipFile(path) as z:
        assert len(set(z.namelist()))==3+2*len(rows) and z.testzip() is None
    print(name,len(rows),path.stat().st_size,flush=True)

pack('Anatomy-Q-100M',good,True)
batch = []
size = 0
part = 1
with zipfile.ZipFile(out/'Anatomy-Q-100M.zip') as archive:
    for r in good:
        extra = sum(archive.getinfo(r[q]).compress_size for q in ('Q1','Q2'))+1000
        if size+extra > 16_000_000:
            pack(f'part-{part:02}',batch,False)
            part += 1
            batch, size = [], 0
        batch.append(r)
        size += extra
    pack(f'part-{part:02}',batch,False)
