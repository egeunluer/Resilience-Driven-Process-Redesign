#!/bin/bash
# Gate D (BPIC 2017, K = 16): export, fidelity, V1-V4, 64-episode benchmark, report
cd "$(dirname "$0")/../.."
set -e
python3 distill_viper.py export   --log bpic2017 --run K16_capnone
python3 distill_viper.py fidelity --log bpic2017 --run K16_capnone > /dev/null
python3 verify_tables.py --log bpic2017
python3 distill_viper.py bench    --log bpic2017
python3 distill_report.py --log bpic2017
