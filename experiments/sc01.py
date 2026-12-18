"""Compatibility entry point for the SC01 playground."""
import sys
from run import ROOT, main

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = [str(ROOT / "cases" / "private" / "suspicious_contact")]
    raise SystemExit(main(args))
