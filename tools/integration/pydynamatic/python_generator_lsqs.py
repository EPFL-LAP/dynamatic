import argparse
import sys
from pathlib import Path

from pydynamatic.flows import fpl22_to_sim
from pydynamatic.utils.paths import Paths

CLOCK_PERIOD = 8.0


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

    try:
        fpl22_to_sim(paths, args.kernel_name, CLOCK_PERIOD)

    except Exception as error:
        print(error)

        # Return code 1 to inform ctest the test failed.
        sys.exit(1)


if __name__ == "__main__":
    main()
