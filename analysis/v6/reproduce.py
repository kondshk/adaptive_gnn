"""Verify the v6 release from repository inputs. Optional CPU replays and TeX build."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / "paper/v6"
STEM = "STAR_GNN_BB_v6"
sys.path.insert(0, str(ROOT))


def run(*args, cwd=ROOT):
    print("Running", *args, flush=True)
    subprocess.run(args, cwd=cwd, check=True)


def py(script, *args):
    run(sys.executable, "-B", str(HERE / script), *args)


def check_text():
    import make_tables as mt
    source = (PAPER/(STEM+".tex")).read_text(encoding="utf-8")
    labels = re.findall(r"\\label\{([^}]+)\}",source)
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}",source))
    assert len(labels)==len(set(labels)) and refs <= set(labels)
    keys = set(re.findall(r"@\w+\{([^,]+),",(PAPER/"references.bib").read_text(encoding="utf-8")))
    cites = {k.strip() for group in re.findall(r"\\cite\{([^}]+)\}",source) for k in group.split(",")}
    assert keys == cites, keys ^ cites
    figures = set(re.findall(r"\\includegraphics\[[^]]+\]\{([^}]+)\}",source))
    assert len(figures)==8 and figures=={p.stem for p in (PAPER/"figures").glob("*.pdf")}
    tex = mt.norm(source)
    for key in ["configs", "gnn_osd", "oracle", "drift"]:
        for row in mt.TABLES[key]():
            assert mt.norm(row.replace("prod-sum","sum-product")) in tex, row
    for token in [r"12.55\%\pm0.57\%",r"4.96\%\pm1.04\%",r"69.7--79.6\%",
                  r"93.2\%",r"55.4\%",r"1{,}319", r"17{,}750",r"10.25 million"]:
        assert token in tex, token
    assert "paper-v5" not in tex and r"\pending" not in tex
    print(len(keys),"references and",len(figures),"figures. All source links resolved.")


def compare_arrays(left, right):
    with np.load(left) as a, np.load(right) as b:
        assert set(a.files)==set(b.files)
        for key in a.files:
            if key != "metadata":  # replay environment can differ
                assert np.array_equal(a[key], b[key]), (left, key)


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    for flag,desc in [
        ("r1","Replay the two test sets and all five checkpoints"),
        ("blocks","Check ten R4 blocks against the original decoder"),
        ("r4","Repeat both R4 experiments including the separate 3M sample"),
        ("figures","Regenerate all eight vector figures with TikZ and Matplotlib"),
        ("build","Run pdfLaTeX, BibTeX and two pdfLaTeX passes")]:
        parser.add_argument("--"+flag,action="store_true",help=desc)
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ["PYTHONUTF8"]="1"
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    base = Path(os.environ.get("V6_RESULTS",ROOT/"runs/v6")).resolve()
    archived = ROOT/"results/v6"
    if base==archived or archived in base.parents:
        raise ValueError("Choose a replay directory outside the archived outcome tree")
    os.environ["V6_RESULTS"]=str(base)
    py("check_baseline.py")
    py("tables.py")
    if args.r1:
        for cmd in ("replay","equal_budget","validate","half_check","transitions","summarize"):
            py("R1/"+cmd+".py")
        for path in (archived/"R1").iterdir():
            replay=base/"R1"/path.name
            if path.suffix==".npz":
                compare_arrays(path,replay)
            elif path.suffix==".csv":
                assert path.read_text()==replay.read_text(),path
    if args.blocks:
        py("R4/check_blocks.py")
    if args.r4:
        for cmd in ("followup","verify","analyze","confirm_288"):
            py("R4/"+cmd+".py")
        py("R4/score_confirmation.py","--control")
        py("R4/score_confirmation.py")
        for part in ["common_p","confirm_288"]:
            name=Path("R4")/part/"paired_outcomes.npz"
            compare_arrays(archived/name,base/name)
    if args.figures:
        py("figures.py")
    check_text()
    if args.build:
        for exe in ["pdflatex","bibtex","pdflatex","pdflatex"]:
            if exe=="bibtex":
                run(exe,STEM,cwd=PAPER)
            else:
                run(exe,"-interaction=nonstopmode","-halt-on-error",STEM+".tex",cwd=PAPER)
        log=(PAPER/(STEM+".log")).read_text(encoding="utf-8",errors="replace")
        assert not re.search(r"undefined|Overfull|float is stuck|multiply defined|Rerun to get",log), "Review build log"
    print("All requested v6 checks passed.")


if __name__=="__main__":
    main()
