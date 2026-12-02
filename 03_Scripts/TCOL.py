import argparse
import numpy as np
import pandas as pd

#----------------------------------------------------------------------------------------------------------------------#
# Settings
#----------------------------------------------------------------------------------------------------------------------#

# Screened transmissivity at wells with a WCR specific capacity: log10( sum_k Kh_k * b_k ), m2/d
#   b_k = screen length inside layer k (full layer thickness, not saturated), fixed by the DIS
#   targets file columns: obsnme, row, col, b1, b2 (written by 06_Setup_PEST-iES_Control_File.py)

parser = argparse.ArgumentParser(description="Screened transmissivity at target wells from the Texture2Par Kh.")
parser.add_argument("kh_file", type=str, help="Texture2Par Kh output (svihm_KH.csv).")
parser.add_argument("targets", type=str, help="Target wells (obsnme, row, col, b1, b2).")
parser.add_argument("--out", type=str, default="tcol.out", help="Output file.")

#----------------------------------------------------------------------------------------------------------------------#
# Main
#----------------------------------------------------------------------------------------------------------------------#

if __name__ == "__main__":

    # Communicate
    print("TCOL.py")

    args = parser.parse_args()
    kh = pd.read_csv(args.kh_file).set_index(['Row', 'Column'])
    tgt = pd.read_csv(args.targets)

    out = []
    for _, t in tgt.iterrows():
        k = kh.loc[(t['row'], t['col'])]
        T = 0.0
        for lay in (1, 2):
            if t[f'b{lay}'] > 0:
                if k[f'Layer{lay}'] <= 0:
                    raise ValueError(f"{t['obsnme']}: screen in inactive layer {lay}")
                T += k[f'Layer{lay}'] * t[f'b{lay}']
        out.append((t['obsnme'], np.log10(T)))

    with open(args.out, 'w') as f:
        for nm, v in out:
            f.write(f'{nm:<24s}{v:20.10e}\n')
    print(', '.join(f'{nm} {10**v:.1f} m2/d' for nm, v in out))
