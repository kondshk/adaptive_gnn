"""Build and test the self-contained transfer manuscript from its Overleaf ZIP."""
from pathlib import Path
import csv
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'paper/v7/transfer'
RESULTS=ROOT/'results/v7/replication'
OUT=ROOT/'output/pdf'
WORK=ROOT/'runs/v7'
NAME='STAR_GNN_BB_v7_transfer'

def records(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def verify():
    tex=(SOURCE/'main.tex').read_text(encoding='utf8')
    rows=(SOURCE/'paired_rows.tex').read_text(encoding='utf8').splitlines()
    seeds=[line for line in rows if '&' in line]
    assert len(seeds)==15
    for i,code in enumerate(['72_12_6','144_12_12','288_12_18']):
        folder=RESULTS/code
        masks=dict(np.load(folder/'masks.npz'))
        diag={r['model']:r for r in records(folder/'mechanism.csv')}
        times={(r['model'],int(r['batch'])):r for r in records(folder/'runtime.csv') if r['seed']=='all'}
        pairs={(r['model'],r['ref']):r for r in records(folder/'paired.csv')}
        for cap in ('10','100'):
            assert masks['fixed_BP_'+cap].shape==(20000,)
            for label in ['fixed_BP_'+cap,'fixed_deep{}_'+cap,'OSD']:
                flags=np.stack([masks[label.format(j)] for j in range(5)])
                assert f'{100*flags.mean():.3f}' in tex
        for j in range(5):
            deep=f'fixed_deep{j}_10'
            fast=f'early_fast{j}_6'
            expected=[j]
            for model,ref in [(deep,'fixed_BP_10'),(fast,'early_BP_10')]:
                f,b=masks[model],masks[ref]
                expected.extend([f.sum(),(~f&b).sum(),(f&~b).sum()])
                assert f.sum()<b.sum()
                if model==deep:
                    expected.append(int(diag[deep]['late_repairs']))
            assert list(map(int,seeds[5*i+j].rstrip(' \\').split('&')[1:]))==expected
        for name,ref in [('fixed_deep_10','fixed_BP_10'),('early_fast_6','early_BP_10')]:
            row=pairs[name,ref]
            assert f"{float(row['gain_pp']):.3f} [{float(row['low_pp']):.3f}, {float(row['high_pp']):.3f}]" in tex
            for key in ['ler','ref_ler']:
                assert f'{float(row[key])*100:.3f}' in tex
        late=[100*int(r['late_repairs'])/int(r['repairs']) for m,r in diag.items() if 'deep' in m]
        assert f'{min(late):.1f}--{max(late):.1f}' in tex
        for key in ['fixed_BP_10','fixed_fast_6','early_BP_10','early_fast_6']:
            assert f"{float(times[key,64]['median_s']):.7f}" in tex
            if key.startswith('early'):
                assert f"{float(times[key,64]['p95_s']):.7f}" in tex
                assert f"{float(times[key,1]['median_s']):.7f}" in tex
        saving=100*(1-float(times['early_fast_6',64]['median_s'])/float(times['early_BP_10',64]['median_s']))
        assert f'{saving:.1f}\\%' in tex
        print('Checked flags, intervals, timing and appendix for',code)
    for fig in re.findall(r'\\includegraphics\[.*?\]\{(.*?)\}',tex):
        assert (SOURCE/'figures'/(fig+'.pdf')).is_file()
    print('All figure sources available')

def main():
    verify()
    OUT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    files=[p for p in SOURCE.rglob('*') if p.suffix in {'.tex','.bib','.bst','.cls','.pdf'}]
    assert all(p.suffix!='.pdf' or p.parent.name=='figures' for p in files)
    with TemporaryDirectory(dir=WORK) as temp:
        temp=Path(temp)
        archive=temp/(NAME+'.zip')
        with ZipFile(archive,'w',compression=ZIP_DEFLATED) as z:
            for p in sorted(files):
                z.write(p,p.relative_to(SOURCE).as_posix())
        with ZipFile(archive) as z:
            assert z.testzip() is None
            assert all(p.read_bytes()==z.read(p.relative_to(SOURCE).as_posix()) for p in files)
            z.extractall(temp)
        latex=['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex']
        for args in [latex,['bibtex','main'],latex,latex,latex]:
            run=subprocess.run(args,cwd=temp,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if run.returncode:
                raise RuntimeError(run.stdout.decode(errors='replace')[-1800:])
        log=(temp/'main.log').read_text(errors='replace')
        bib=(temp/'main.blg').read_text(errors='replace')
        assert not re.search(r'Overfull|undefined|multiply defined|float is stuck|Rerun to get|LaTeX Warning:',log)
        assert 'Warning--' not in bib
        aux=(temp/'main.aux').read_text()
        print('Bibliography entries',aux.count(r'\bibcite{'))
        print(next(line for line in log.splitlines() if 'Output written on' in line))
        for line in log.splitlines():
            if ' Warning:' in line:
                print(line)
        shutil.copyfile(temp/'main.pdf',OUT/(NAME+'.pdf'))
        shutil.copyfile(archive,OUT/archive.name)
        print('Verified',len(files),'source files in the compiled ZIP')

if __name__=='__main__':
    main()
