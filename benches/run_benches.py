#!/usr/bin/env python3

import argparse
import csv
import subprocess
import pathlib
import os
import sys
from dataclasses import dataclass

@dataclass
class exec_environment:
    code_hash: str
    benchcode_hash: str
    hostname: str

@dataclass
class datapoint:
    name: str
    value: float
    value_type: str
    env: exec_environment

def do_embedded_test(row):
    env_str = "" if ("Environment" not in row) else "env " + row["Environment"]
    t = subprocess.run(env_str + row["Command line"],\
        shell=True, stdout=subprocess.PIPE, stderr=sys.stderr, check=True)
    lines = t.stdout.decode().splitlines()
    results = []
    for l in lines:
        if l.endswith( ("TIME_s", "MEMORY_kB") ):
            fields = l.split('\t')
            results.append( ( float(fields[1]), fields[-1]) )
    return results

def do_external_test(row):
    env_str = "" if ("Environment" not in row) else "env " + row["Environment"]

    t = subprocess.run("/usr/bin/env time --format 'timeinfo %e %M' " + env_str + row["Command line"],\
        shell=True, capture_output=True, check=True)

    timereport = t.stderr.decode().splitlines()[-1]
    if not timereport.startswith("timeinfo"):
        raise RuntimeError("Unable to read timing info from external bench " + row["Name"])

    records = timereport.split(' ')

    return [(float(records[1]), "TIME_s"), (float(records[2]), "MEMORY_kB")]

def get_environment(parser):
    hostname = os.uname().nodename

    if(parser.benchrev is None):
        return exec_environment(parser.coderev,
                                parser.coderev,
                                hostname)
    else:
        return exec_environment(parser.coderev,
                                parser.benchrev,
                                hostname)


# For now, simple logging. But we definitely want a database
def report_datapoint(d : datapoint, file):
    print(d.env.hostname, d.env.benchcode_hash, d.env.code_hash, \
        d.name, d.value, d.value_type, file=file, flush=True)


def run_test(test):
    if(row["Type"] == "Embedded"):
        res = do_embedded_test(row)
    elif(row["Type"] == "External"):
        res = do_external_test(row)
    else:
        raise TypeError("Unknown bench type")
    return res

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="run_benches.py",
        description="Collect benchmark results from a build tree")
    parser.add_argument('--coderev', required=True)
    parser.add_argument('files', nargs='+')
    parser.add_argument('--benchrev')
    parser.add_argument('--output')
    parser.add_argument('--strict', action="store_true")
    parser.add_argument('--only', nargs='+') # run only some tests

    args = parser.parse_args()

    exec_env = get_environment(args)
    basepath = os.getcwd()

    runlist = args.only

    with (sys.stdout if (args.output is None) else open(args.output, mode='a', buffering=1))\
    as ofile:
        for path in args.files:
            p = pathlib.Path(path)
            fname = p.name
            dname = p.parent
            with open(p, newline='') as bfile:
                os.chdir(dname)
                torun = csv.DictReader(bfile, delimiter=',', escapechar='\\')
                for row in torun:
                    if (runlist is not None) and row["Name"] not in runlist:
                        continue
                    print("Running benchmark", row["Name"], "...", \
                            file=sys.stderr)

                    try:
                        res = run_test(row)
                        for datum in res :
                            v, vt = datum
                            report_datapoint( \
                                datapoint(row["Name"], v, vt, exec_env), ofile)
                        print(row["Name"], "OK", file=sys.stderr)
                    except TypeError as e:
                        print("Unhandled bench", row["Name"], "skipping", file=sys.stderr)
                        if(args.strict):
                            exit(1)
                    except subprocess.SubprocessError as e:
                        print("Error running", row["Name"], "skipping", file=sys.stderr)
                        print(e, file=sys.stderr)
                        print(row["Name"], "stdout was:", file=sys.stderr)
                        print(e.stdout.decode(), file=sys.stderr)
                        if(e.stderr is not None):
                            print(e.stderr.decode(), file=sys.stderr)
                        if(args.strict):
                            exit(1)
                    except BaseException as e:
                        print(e, file=sys.stderr)
                        if(args.strict):
                            exit(1)
                os.chdir(basepath)
