import argparse
from mmcv import Config
from torchpack.utils.config import configs
from visualize import recursive_eval  # reuse helper from tools/visualize.py

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", metavar="FILE")
    args, opts = parser.parse_known_args()

    configs.load(args.config, recursive=True)
    configs.update(opts)

    cfg = Config(recursive_eval(configs), filename=args.config)
    print(cfg.text)

if __name__ == "__main__":
    main()