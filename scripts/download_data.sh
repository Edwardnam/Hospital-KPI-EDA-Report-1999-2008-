#!/usr/bin/env bash
# Downloads the "Diabetes 130-US Hospitals for Years 1999-2008" dataset from the UCI ML Repository
# (CC BY 4.0). https://archive.ics.uci.edu/dataset/296
set -euo pipefail
mkdir -p data
curl -fL -o data/diabetes.zip \
  "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
unzip -o -j data/diabetes.zip "*diabetic_data.csv" "*IDs_mapping.csv" -d data
rm data/diabetes.zip
wc -l data/diabetic_data.csv   # expect 101767 lines (101,766 encounters + header)
