#!/bin/bash
# Gate C (BPIC 2019): size sweep without a cap, K ascending; stop one K after the first
# K whose tree is not significantly worse than the agent on the 48 evaluation episodes.
cd "$(dirname "$0")/../.."
met=0
for K in 2 4 8 12 16 24 32; do
  python3 distill_viper.py viper --log bpic2019 --K $K --cap none || exit 1
  ok=$(python3 - "$K" <<'PY'
import sys, rims_path, distill_viper as dv, json
D = dv.Distiller('bpic2019')
s = D.select('none')
row = next(r for r in s['curve'] if r['K'] == int(sys.argv[1]))
print(f"K={row['K']} objective {row['objective']:.3f} vs agent {row['vs_agent']:+.3f} ± {row['ci']:.3f} "
      f"rules {row['total_rules']} weighted agreement {row['weighted_agreement']:.3f}", file=sys.stderr)
print(1 if row['vs_agent'] - row['ci'] <= 0 else 0)
PY
)
  [ "$met" = 1 ] && break
  [ "$ok" = 1 ] && met=1
done
python3 distill_viper.py select --log bpic2019 --cap none
