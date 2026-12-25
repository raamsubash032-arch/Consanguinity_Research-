"""Run the prediction analysis (manuscript Table 6) on the authorized export ZIP.

Usage: python run_all.py PATH/TO/NFHS_SouthIndia_consanguinity_datasets_v3.zip NEW_OUTPUT_DIR

The output directory must not exist yet. It receives the search, locked settings,
results, private model files and the aggregate tables. Keep it out of Git.
"""
import os
import sys
import shutil
import subprocess
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input_zip', type=Path)
    p.add_argument('output', type=Path, help='new, private local directory')
    opt = p.parse_args()
    source = opt.input_zip.resolve(strict=True)
    out = opt.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    prefix = Path(__file__).resolve().parent

    def execute(script, *args):
        subprocess.run([sys.executable, str(prefix / script), *map(str, args)], cwd=out, check=True)

    for s in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[s] = '1'
    # The PSU bootstrap (src/export_ci.py) orders tied stratum codes with np.argsort,
    # whose tie order differs between numpy's AVX-512 and AVX2 sort kernels. The
    # archived results were produced on the AVX2 path, so switch off any AVX-512
    # features this CPU has (no effect on CPUs without them).
    import numpy
    from numpy._core._multiarray_umath import __cpu_features__ as cpu
    off = [f for f in ('X86_V4', 'AVX512_ICL', 'AVX512_SPR') if cpu.get(f)]
    if off and 'NPY_DISABLE_CPU_FEATURES' not in os.environ:
        os.environ['NPY_DISABLE_CPU_FEATURES'] = ' '.join(off)
    execute('checks.py', source, prefix / 'baseline' / 'stats.json')    # cohorts and pregnancy-calendar linkage
    execute('splits.py', source)                                        # PSU-grouped splits
    execute('search43.py', source, out / 'search')                      # XGBoost search (3 grouped folds)
    execute('selection43.py', source, out)                              # lock settings per model
    execute('evaluate43.py', source, out, prefix / 'baseline')          # test metrics, recalibration, bootstrap, SHAP
    execute('later43.py', source, out)                                  # later-birth transfer check
    # Compare with the archived results. Logistic regression reproduces exactly; tuned
    # XGBoost can differ slightly on another operating system or CPU (see README), so a
    # difference is reported here instead of stopping the run.
    check = subprocess.run([sys.executable, str(prefix / 'verify_results.py'), str(out), str(prefix / 'reference')], cwd=out)
    shutil.copyfile(prefix / 'extract43.py', out / 'extract43.py')
    subprocess.run([sys.executable, 'extract43.py'], cwd=out, check=True)  # writes out/tables/*.csv
    if check.returncode == 0:
        print('Done. All results match the archived results in reference/. Tables are in', out / 'tables')
    else:
        print('Done, but some results differ from the archived results in reference/ (see the message above).')
        print('Tables are in', out / 'tables', '- compare them with results/*.csv.')


if __name__ == '__main__':
    main()
