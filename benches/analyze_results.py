#!/usr/bin/env python3

import argparse
import csv
import os
import sys
import statistics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="compare.py",
        description="Analyze benchmark results")
    parser.add_argument('compared_rev')
    parser.add_argument('base_rev')
    parser.add_argument('resultfile')
    parser.add_argument('--strict', action="store_true",\
        help="fail if a test in the tester revision has no older equivalent")
    parser.add_argument('--summarize', action="store_true",\
        help="only print significant differences")

    significant_tests = []
    regression=False

    args = parser.parse_args()

    # 0 is @, 1 is hostname, 2 is bench_code rev, 3 is code_rev, 4 is name
    # 5 is value and 6 is value type
    with open(args.resultfile) as rfile:
        results = [x for x in csv.reader(rfile, delimiter=' ')]
        dps = [ x for x in results if x[3] == args.compared_rev ]
        refdps = [ x for x in results if x[3] == args.base_rev ]
        tests_ran = { x[4] for x in dps }
        for t in tests_ran:
            found_match = False
            env_tuple = { (x[1], x[2]) for x in dps if x[4] == t }
            for e in env_tuple:
                datum_types =  { x[6] for x in dps if (x[4] == t and (x[1],x[2]) == e)}
                for dt in datum_types:
                    compared_side_samples = \
                        [ float(x[5]) for x in dps if ((x[1],x[2]) == e \
                                              and x[4]==t and x[6] == dt)]
                    base_side_samples = \
                        [ float(x[5]) for x in refdps if((x[1],x[2]) == e \
                                              and x[4] == t and x[6] == dt) ]
                    if(len(base_side_samples) == 0):
                        continue
                    found_match = True
                    diff = statistics.mean(compared_side_samples)/statistics.mean(base_side_samples) - 1.0

                    if abs(diff)>0.02 or not args.summarize:
                        print("{} on {}: {:.1%}".format(t,e,diff),file=sys.stderr)

                    if diff > 0.02:
                        regression=True

                    # Significance threshold is up for debate
                    if(abs(diff) > 0.02):
                        significant_tests.append(t)
                if( not found_match ):
                    if(args.strict):
                        print("Error: Cannot properly compare on test {}".format(t), file=sys.stderr)
                        exit(2)
                    else:
                        print("Warning: test {} has no equivalent in reference set.".format(t), file=sys.stderr)

    if not args.summarize:
        print(' '.join(significant_tests))
    exit(0 if not regression else 1)
