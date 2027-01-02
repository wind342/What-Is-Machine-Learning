"""Package from the workspace. Run the packaged script to check recorded results."""
import csv
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SMALL = "attention_family_v1"
TEXT = "wikitext103_reach3_v1"


def verify(root):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    lab = root/"experiments"
    subprocess.run([sys.executable, "-B", str(lab/SMALL/"verify.py")], check=True)
    def rows(file):
        with (lab/TEXT/(file+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    def metric(file, field, expected, factor=1, **filters):
        group = [r for r in rows(file) if all(r[k]==v for k,v in filters.items())]
        assert sorted(int(r["seed"]) for r in group)==[101,102,103]
        value = factor*mean(float(r[field]) for r in group)
        print(field,filters,value)
        assert format(value, ".2f" if factor==100 else ".4f")==expected
    for a,score in zip(("reach","route","transformer"),("1.7665","1.5723","1.5094")):
        metric("endpoints","test_bpb",score,arch=a)
    for mode,score in (("learned","1.5670"),("uniform","1.7634")):
        metric("controls","bpb",score,mode=mode)
    for r in rows("interventions"):
        assert int(r["n"])==3209 and abs(int(r["correct"])/3209-float(r["accuracy"]))<1e-10
    for edit,score in (("natural","49.14"),("matched","38.29"),("control","48.98")):
        metric("interventions","accuracy",score,100,arch="route",edit=edit)
    for field,score in (("matched","28.91"),("control","0.16")):
        metric("read_weights",field,score,100)
    data = {(r["seed"],r["arch"]):r for r in rows("endpoints")}
    for seed in ("101","102","103"):
        route,base = [data[seed,a] for a in ("route","reach")]
        assert int(route["cache_bytes"])-int(base["cache_bytes"])==2**20
        assert int(route["parameters"])-int(base["parameters"])==12288
        assert float(route["max_logit_diff"])<=2.7e-5
    print("Transport supplement verified.")


def package():
    base = HERE.parents[1]
    verify(base)
    dest=base/"output/pdf/paper25_v9/Transport_Supplement.zip"
    dest.parent.mkdir(parents=True,exist_ok=True)
    files = {
        SMALL:"count.py verify.py original.py tables.csv original.csv",
        "indirect_composition_v1":"models.py task.py run.py",
        "indirect_composition_v2":"sweep.py",
        "ode1_reach2_v1":"reach2.py",
        TEXT:"endpoints.csv interventions.csv read_weights.csv controls.csv model.py cache.py intervene.py audit.py run.py",
        "wikitext103_axis_v1":"decode.py"}
    with ZipFile(dest,"w",ZIP_DEFLATED) as z:
        z.write(HERE/"supplement.py","supplement.py")
        z.write(HERE/"supplement.md","README.md")
        for study,names in files.items():
            for name in names.split():
                path=Path("experiments")/study/name
                z.write(base/path,path.as_posix())
    with ZipFile(dest) as z:
        assert z.testzip() is None
    print(dest.name,dest.stat().st_size)


if __name__=="__main__":
    if (HERE/"experiments").is_dir():
        verify(HERE)
    else:
        package()
