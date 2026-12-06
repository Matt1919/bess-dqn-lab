"""Run the same training and analysis as the web app."""
import argparse
from pathlib import Path

from .workbench import (backtest, describe_part, load_default, load_model,
                        read_prices, result_zip, train_run, usable_prices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train', help='Train original N3 for 160 episodes per seed')
    train.add_argument('--csv', type=Path, help='Omit to reproduce bundled NSW1 training')
    train.add_argument('--seeds', type=int, nargs='+', default=[7])
    train.add_argument('--output', type=Path, required=True, help='New output directory; never overwritten')
    analyze = commands.add_parser('analyze', help='Backtest bundled N3 on default or uploaded prices')
    analyze.add_argument('--csv', type=Path)
    analyze.add_argument('--seed', type=int, choices=[7, 19, 42], default=7)
    analyze.add_argument('--output', type=Path, required=True, help='New ZIP file')
    args = parser.parse_args()
    if args.command == 'train':
        if len(set(args.seeds)) != len(args.seeds) or not all(0 <= s < 2**31 for s in args.seeds):
            parser.error('Use unique seeds between 0 and 2147483647.')
        train_run(args.output, args.csv, args.seeds)
    else:
        frame = read_prices(args.csv.read_bytes()) if args.csv else load_default()
        part = usable_prices(frame) if args.csv else frame[frame.timestamp >= '2026-01-01']
        model = load_model(args.seed)
        log = backtest(frame, part, model)
        with args.output.open('xb') as stream:
            stream.write(result_zip(log, {'period': describe_part(part), 'seed': args.seed,
                                         'role': 'transfer backtest' if args.csv else 'known development period'}, model))
        print(args.output)


if __name__ == '__main__':
    main()
