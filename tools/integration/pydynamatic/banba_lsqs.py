import argparse
import sys
from pathlib import Path

from pydynamatic.compile.blocks import get_banba_arch_pass
from pydynamatic.flows import fpl22_banba_to_sim
from pydynamatic.utils.paths import Paths

ARRAY_NAME = "array_name"
LD_Q_DEPTH = "ld_q_depth"
ST_Q_DEPTH = "st_q_depth"
GA_FIFO_DEPTH = "ga_fifo_depth"
LD_PORT_ADDR_FIFO_DEPTHS = "ld_port_addr_fifo_depths"
LD_PORT_DATA_FIFO_DEPTHS = "ld_port_data_fifo_depths"
ST_PORT_ADDR_FIFO_DEPTHS = "st_port_addr_fifo_depths"
ST_PORT_DATA_FIFO_DEPTHS = "st_port_data_fifo_depths"

CLOCK_PERIOD = 8.0

KERNELS = {
    "histogram": [
        {
            ARRAY_NAME: "hist",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 10,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [1],
            LD_PORT_DATA_FIFO_DEPTHS: [0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "triangular": [
        {
            ARRAY_NAME: "a",
            LD_Q_DEPTH: 3,
            ST_Q_DEPTH: 5,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 2],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "gemver": [
        {
            ARRAY_NAME: "x",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 9,
            GA_FIFO_DEPTH: 3,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 2, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0, 4],
            ST_PORT_ADDR_FIFO_DEPTHS: [0, 3],
            ST_PORT_DATA_FIFO_DEPTHS: [0, 6],
        },
        {
            ARRAY_NAME: "a",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 4,
            GA_FIFO_DEPTH: 6,
            LD_PORT_ADDR_FIFO_DEPTHS: [3, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "polyn_mult": [
        {
            ARRAY_NAME: "out",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 4,
            GA_FIFO_DEPTH: 6,
            LD_PORT_ADDR_FIFO_DEPTHS: [],
            LD_PORT_DATA_FIFO_DEPTHS: [],
            ST_PORT_ADDR_FIFO_DEPTHS: [0, 5, 7],
            ST_PORT_DATA_FIFO_DEPTHS: [0, 0, 2],
        },
    ],
    "matrix_power": [
        {
            ARRAY_NAME: "mat",
            LD_Q_DEPTH: 3,
            ST_Q_DEPTH: 5,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 2],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "gaussian": [
        {
            ARRAY_NAME: "a",
            LD_Q_DEPTH: 3,
            ST_Q_DEPTH: 5,
            GA_FIFO_DEPTH: 1,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [3, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "bicg": [
        {
            ARRAY_NAME: "s",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 5,
            GA_FIFO_DEPTH: 5,
            LD_PORT_ADDR_FIFO_DEPTHS: [3],
            LD_PORT_DATA_FIFO_DEPTHS: [2],
            ST_PORT_ADDR_FIFO_DEPTHS: [4],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "bicg_float": [
        {
            ARRAY_NAME: "s",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0],
            LD_PORT_DATA_FIFO_DEPTHS: [0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "atax": [
        {
            ARRAY_NAME: "y",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 5,
            GA_FIFO_DEPTH: 5,
            LD_PORT_ADDR_FIFO_DEPTHS: [3],
            LD_PORT_DATA_FIFO_DEPTHS: [2],
            ST_PORT_ADDR_FIFO_DEPTHS: [5],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "atax_float": [
        {
            ARRAY_NAME: "y",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 11,
            GA_FIFO_DEPTH: 8,
            LD_PORT_ADDR_FIFO_DEPTHS: [1],
            LD_PORT_DATA_FIFO_DEPTHS: [5],
            ST_PORT_ADDR_FIFO_DEPTHS: [7],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "symm_float": [
        {
            ARRAY_NAME: "C",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 8,
            GA_FIFO_DEPTH: 6,
            LD_PORT_ADDR_FIFO_DEPTHS: [3, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [4, 0],
            ST_PORT_DATA_FIFO_DEPTHS: [0, 0],
        },
    ],
    "syr2k_float": [
        {
            ARRAY_NAME: "C",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 7,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            ST_PORT_DATA_FIFO_DEPTHS: [0, 0],
        },
    ],
    "lu": [
        {
            ARRAY_NAME: "A_prime",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 4,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
        {
            ARRAY_NAME: "P",
            LD_Q_DEPTH: 3,
            ST_Q_DEPTH: 3,
            GA_FIFO_DEPTH: 5,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [4, 0, 0],
            ST_PORT_DATA_FIFO_DEPTHS: [0, 0, 0],
        },
        {
            ARRAY_NAME: "U",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
        {
            ARRAY_NAME: "L",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 1,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [1, 0],
            ST_PORT_DATA_FIFO_DEPTHS: [1, 0],
        },
    ],
    "jacobi_1d_imper": [
        {
            ARRAY_NAME: "B",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 3,
            LD_PORT_ADDR_FIFO_DEPTHS: [3],
            LD_PORT_DATA_FIFO_DEPTHS: [0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
        {
            ARRAY_NAME: "A",
            LD_Q_DEPTH: 6,
            ST_Q_DEPTH: 7,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [2],
            ST_PORT_DATA_FIFO_DEPTHS: [2],
        },
    ],
    "insertion_sort": [
        {
            ARRAY_NAME: "A",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            ST_PORT_DATA_FIFO_DEPTHS: [0, 0],
        },
    ],
    "gemver_float": [
        {
            ARRAY_NAME: "x",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 11,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            ST_PORT_DATA_FIFO_DEPTHS: [0, 1],
        },
        {
            ARRAY_NAME: "A",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 15,
            GA_FIFO_DEPTH: 4,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "matching": [
        {
            ARRAY_NAME: "vertices",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 3,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            ST_PORT_DATA_FIFO_DEPTHS: [0, 0],
        },
    ],
    "matching_2": [
        {
            ARRAY_NAME: "vertices",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 3,
            GA_FIFO_DEPTH: 1,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            ST_PORT_DATA_FIFO_DEPTHS: [0, 0],
        },
    ],
    "get_tanh": [
        {
            ARRAY_NAME: "A",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0],
            LD_PORT_DATA_FIFO_DEPTHS: [0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "kernel_2mm": [
        {
            ARRAY_NAME: "tmp",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0],
            LD_PORT_DATA_FIFO_DEPTHS: [2],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "kernel_2mm_float": [
        {
            ARRAY_NAME: "tmp",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0],
            LD_PORT_DATA_FIFO_DEPTHS: [0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "kernel_3mm": [
        {
            ARRAY_NAME: "F",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0],
            LD_PORT_DATA_FIFO_DEPTHS: [0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
        {
            ARRAY_NAME: "E",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0],
            LD_PORT_DATA_FIFO_DEPTHS: [0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "kernel_3mm_float": [
        {
            ARRAY_NAME: "F",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0],
            LD_PORT_DATA_FIFO_DEPTHS: [0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
        {
            ARRAY_NAME: "E",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0],
            LD_PORT_DATA_FIFO_DEPTHS: [0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
    ],
    "kmp": [
        {
            ARRAY_NAME: "kmpNext",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            ST_PORT_DATA_FIFO_DEPTHS: [0, 0],
        },
    ],
    "covariance": [
        {
            ARRAY_NAME: "mean",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 2,
            GA_FIFO_DEPTH: 2,
            LD_PORT_ADDR_FIFO_DEPTHS: [0],
            LD_PORT_DATA_FIFO_DEPTHS: [2],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
        },
        {
            ARRAY_NAME: "symmat",
            LD_Q_DEPTH: 2,
            ST_Q_DEPTH: 3,
            GA_FIFO_DEPTH: 0,
            LD_PORT_ADDR_FIFO_DEPTHS: [],
            LD_PORT_DATA_FIFO_DEPTHS: [],
            ST_PORT_ADDR_FIFO_DEPTHS: [0, 0],
            ST_PORT_DATA_FIFO_DEPTHS: [0, 0],
        },
        {
            ARRAY_NAME: "data",
            LD_Q_DEPTH: 3,
            ST_Q_DEPTH: 4,
            GA_FIFO_DEPTH: 3,
            LD_PORT_ADDR_FIFO_DEPTHS: [0, 0, 0],
            LD_PORT_DATA_FIFO_DEPTHS: [0, 0, 0],
            ST_PORT_ADDR_FIFO_DEPTHS: [0],
            ST_PORT_DATA_FIFO_DEPTHS: [0],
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
    args = parser.parse_args()

    src_dir = args.dynamatic_dir / "integration-test" / args.kernel_name

    paths = Paths(
        dynamatic_dir=args.dynamatic_dir,
        src_dir=src_dir,
        output_dir=args.output_dir,
    )

    banba_arch_passes = []

    for lsq in KERNELS[args.kernel_name]:
        banba_arch_passes.append(
            get_banba_arch_pass(
                array_name=lsq[ARRAY_NAME],
                shared_qs=True,
                ld_q_depth=lsq[LD_Q_DEPTH],
                st_q_depth=lsq[ST_Q_DEPTH],
                ga_fifo_depth=lsq[GA_FIFO_DEPTH],
                ld_port_addr_fifo_depths=lsq[LD_PORT_ADDR_FIFO_DEPTHS],
                ld_port_data_fifo_depths=lsq[LD_PORT_DATA_FIFO_DEPTHS],
                st_port_addr_fifo_depths=lsq[ST_PORT_ADDR_FIFO_DEPTHS],
                st_port_data_fifo_depths=lsq[ST_PORT_DATA_FIFO_DEPTHS],
            )
        )

    try:
        fpl22_banba_to_sim(
            paths,
            args.kernel_name,
            CLOCK_PERIOD,
            banba_arch_passes,
        )

    except Exception as error:
        print(error)

        # Return code 1 to inform ctest the test failed.
        sys.exit(1)


if __name__ == "__main__":
    main()
