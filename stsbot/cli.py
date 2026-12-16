"""Shared command-line argument types."""

import argparse


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def seed_value(value):
    n = int(value)
    if not 0 <= n < 2**63:
        raise argparse.ArgumentTypeError("expected an integer between 0 and 2^63 - 1")
    return n
