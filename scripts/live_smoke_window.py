"""Keep the timed paid smoke inside one UTC daily budget."""

import sys

RUN_TIMEOUT_SECONDS = 15 * 60


def fits_before_utc_midnight(epoch_seconds: float) -> bool:
    seconds_per_day = 24 * 60 * 60
    return epoch_seconds % seconds_per_day + RUN_TIMEOUT_SECONDS < seconds_per_day


if __name__ == "__main__":
    sys.exit(not fits_before_utc_midnight(int(sys.argv[1])))
