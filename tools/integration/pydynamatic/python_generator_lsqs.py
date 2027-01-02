import argparse
import sys
from pathlib import Path

from pydynamatic.compile.blocks import get_lsq_depths_pass
from pydynamatic.flows import (
    fpl22_lsq_depths_to_sim,
    fpl22_lsq_depths_to_synth,
)
from pydynamatic.collate_results import (
    collate_and_write_post_sim_results,
    collate_and_write_post_synth_results,
)
from pydynamatic.utils.paths import Paths

ARRAY_NAME = "array_name"
LD_Q_DEPTH = "ld_q_depth"
ST_Q_DEPTH = "st_q_depth"

CLOCK_PERIOD = 8.0

KERNELS = {
    "histogram": [
        {
            ARRAY_NAME: "hist",
            LD_Q_DEPTH: 5,
            ST_Q_DEPTH: 13,
        },
    ],
    "triangular": [
        {
            ARRAY_NAME: "a",
            LD_Q_DEPTH: 13,
            ST_Q_DEPTH: 9,
        },
    ],
    "gemver": [
        {
            ARRAY_NAME: "x",
            LD_Q_DEPTH: 8,
            ST_Q_DEPTH: 2,
        },
        {
            ARRAY_NAME: "a",
            LD_Q_DEPTH: 5,
            ST_Q_DEPTH: 10,
        },
    ],
    "polyn_mult": [
        {
            ARRAY_NAME: "out",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 9,
        },
    ],
    "matrix_power": [
        {
            ARRAY_NAME: "mat",
            LD_Q_DEPTH: 15,
            ST_Q_DEPTH: 10,
        },
    ],
    "gaussian": [
        {
            ARRAY_NAME: "a",
            LD_Q_DEPTH: 10,
            ST_Q_DEPTH: 6,
        },
    ],
    "bicg": [
        {
            ARRAY_NAME: "s",
            LD_Q_DEPTH: 7,
            ST_Q_DEPTH: 10,
        },
    ],
    "bicg_float": [
        {
            ARRAY_NAME: "s",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
        },
    ],
    "atax": [
        {
            ARRAY_NAME: "y",
            LD_Q_DEPTH: 6,
            ST_Q_DEPTH: 9,
        },
    ],
    "atax_float": [
        {
            ARRAY_NAME: "y",
            LD_Q_DEPTH: 5,
            ST_Q_DEPTH: 10,
        },
    ],
    "symm_float": [
        {
            ARRAY_NAME: "C",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 4,
        },
    ],
    "syr2k_float": [
        {
            ARRAY_NAME: "C",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
        },
    ],
    "lu": [
        {
            ARRAY_NAME: "A_prime",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 3,
        },
        {
            ARRAY_NAME: "P",
            LD_Q_DEPTH: 3,
            ST_Q_DEPTH: 6,
        },
        {
            ARRAY_NAME: "U",
            LD_Q_DEPTH: 3,
            ST_Q_DEPTH: 2,
        },
        {
            ARRAY_NAME: "L",
            LD_Q_DEPTH: 3,
            ST_Q_DEPTH: 4,
        },
    ],
    "jacobi_1d_imper": [
        {
            ARRAY_NAME: "B",
            LD_Q_DEPTH: 4,
            ST_Q_DEPTH: 3,
        },
        {
            ARRAY_NAME: "A",
            LD_Q_DEPTH: 7,
            ST_Q_DEPTH: 5,
        },
    ],
    "insertion_sort": [
        {
            ARRAY_NAME: "A",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
        },
    ],
    "gemver_float": [
        {
            ARRAY_NAME: "x",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 3,
        },
        {
            ARRAY_NAME: "A",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 14,
        },
    ],
    "matching": [
        {
            ARRAY_NAME: "vertices",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 3,
        },
    ],
    "matching_2": [
        {
            ARRAY_NAME: "vertices",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 3,
        },
    ],
    "get_tanh": [
        {
            ARRAY_NAME: "A",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
        },
    ],
    "kernel_2mm": [
        {
            ARRAY_NAME: "tmp",
            LD_Q_DEPTH: 5,
            ST_Q_DEPTH: 2,
        },
    ],
    "kernel_2mm_float": [
        {
            ARRAY_NAME: "tmp",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
        },
    ],
    "kernel_3mm": [
        {
            ARRAY_NAME: "F",
            LD_Q_DEPTH: 5,
            ST_Q_DEPTH: 2,
        },
        {
            ARRAY_NAME: "E",
            LD_Q_DEPTH: 5,
            ST_Q_DEPTH: 2,
        },
    ],
    "kernel_3mm_float": [
        {
            ARRAY_NAME: "F",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
        },
        {
            ARRAY_NAME: "E",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
        },
    ],
    "kmp": [
        {
            ARRAY_NAME: "kmpNext",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
        },
    ],
    "covariance": [
        {
            ARRAY_NAME: "mean",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
        },
        {
            ARRAY_NAME: "symmat",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 3,
        },
        {
            ARRAY_NAME: "data",
            LD_Q_DEPTH: 6,
            ST_Q_DEPTH: 3,
        },
    ],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dynamatic-dir",
        type=Path,
        required=True,
        help="absolute path of the top folder of Dynamatic",
    )
    parser.add_argument(
        "--kernel-name",
        required=True,
        help="name of the kernel, e.g. histogram",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="absolute path of the output folder",
    )
    parser.add_argument(
        "--synth",
        action="store_true",
        help="also synthesize the circuit with Vivado",
    )
    args = parser.parse_args()

    src_dir = args.dynamatic_dir / "integration-test" / args.kernel_name

    paths = Paths(
        dynamatic_dir=args.dynamatic_dir,
        src_dir=src_dir,
        output_dir=args.output_dir,
    )

    lsq_depths_passes = []

    for lsq in KERNELS[args.kernel_name]:
        lsq_depths_passes.append(
            get_lsq_depths_pass(
                array_name=lsq[ARRAY_NAME],
                ld_q_depth=lsq[LD_Q_DEPTH],
                st_q_depth=lsq[ST_Q_DEPTH],
            )
        )

    try:
        if args.synth:
            fpl22_lsq_depths_to_synth(
                paths,
                args.kernel_name,
                CLOCK_PERIOD,
                lsq_depths_passes,
            )

            collate_and_write_post_synth_results(paths)
        else:
            fpl22_lsq_depths_to_sim(
                paths,
                args.kernel_name,
                CLOCK_PERIOD,
                lsq_depths_passes,
            )

            collate_and_write_post_sim_results(paths)

    except Exception as error:
        print(error)

        # Return code 1 to inform ctest the test failed.
        sys.exit(1)


if __name__ == "__main__":
    main()
