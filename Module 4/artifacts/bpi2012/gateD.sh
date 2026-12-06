#!/bin/bash
# Gate D (BPI 2012, K = 16): export, fidelity, V1-V4, 64-episode benchmark, report
cd "$(dirname "$0")/../.."
set -e
python3 distill_viper.py export   --log bpi2012 --run K16_capnone
python3 distill_viper.py fidelity --log bpi2012 --run K16_capnone > /dev/null
python3 verify_tables.py --log bpi2012
python3 distill_viper.py bench    --log bpi2012
python3 distill_report.py --log bpi2012
