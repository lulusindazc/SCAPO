import argparse, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseudo_seg import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('category'); ap.add_argument('dump'); ap.add_argument('--out', required=True)
    ap.add_argument('--th', type=float, default=0.8)
    a = ap.parse_args()
    _, names = load(a.category, 'train')
    pr = torch.load(a.dump)
    P = torch.stack([pr[n].float() for n in names])
    mx, am = P.max(-1)
    lab = torch.where(mx > a.th, am, torch.full_like(am, -1))
    v = lab >= 0
    print(f'{a.category}: coverage {v.float().mean():.3f}')
    torch.save({n: lab[i].to(torch.int8) for i, n in enumerate(names)}, a.out)
    print('saved', a.out)


if __name__ == '__main__':
    main()
