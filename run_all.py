"""Same as ``python -m src.run_all``; kept for older instructions."""
import sys

from src.run_all import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
