"""Export only pinned inputs. Never modify the source repository."""
import subprocess,sys,zipfile,tempfile,shutil
from pathlib import Path
from check import verify
KIT=Path(__file__).resolve().parents[1]
REV='4c2d9f44d95634f6a3ee19091912bc572374e749'
def run(repo):
    paths=(KIT/'inputs.txt').read_text(encoding='utf8').splitlines()
    if len(set(paths))!=137 or len(paths)!=137:raise ValueError('Expected 137 input files')
    if not (KIT/'Results/audit.json').is_file() or not (KIT/'Tables/numbers.tex').is_file():
        raise FileNotFoundError('Expected Results/audit.json and Tables/numbers.tex in '+str(KIT))
    print('Input commit:',REV,flush=True)
    with tempfile.TemporaryDirectory() as td:
        out=Path(td)/'output'
        out.mkdir()
        d=Path(td)
        z=d/'input.zip'
        subprocess.run(['git','-C',str(repo),'archive','--format=zip','--output='+str(z),REV,'--',*paths],check=True)
        with zipfile.ZipFile(z) as archive:
            if {f.filename for f in archive.infolist() if not f.is_dir()}!=set(paths):
                raise ValueError('Missing or unexpected input')
            archive.extractall(d)
        print('Verified input list: 137 files',flush=True)
        def call(name,*args):
            subprocess.run([sys.executable,'-X','utf8','-u',str(KIT/'Code'/name),*args],cwd=d,check=True)
        call('analysis.py')
        shutil.move(str(d/'Results'),str(out/'Results'))
        call('make_tables.py','--repo','.', '--out',str(out/'Tables'),'--ddr-metrics',str(out/'Results/ddr_metrics.csv'),'--ddr-robust',str(out/'Results/ddr_robust.csv'))
        verify(out,KIT)
if __name__=='__main__':
    repo=subprocess.check_output(['git','-C',str(KIT),'rev-parse','--show-toplevel'],text=True).strip()
    run(Path(repo))
