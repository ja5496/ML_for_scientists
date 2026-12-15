#!/bin/bash
# Clone the N-DNS repository (fork of the community copy of Intel's archived repo) next to this project.
# No submodules (microsoft_dns points to an SSH remote and is only needed for the DNS corpus).
# Large files are left as Git LFS pointers; the scoring code does not need them.
set -e
cd "$(dirname "$0")/.."
mkdir -p external
if [ ! -d external/IntelNeuromorphicDNSChallenge ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/ja5496/IntelNeuromorphicDNSChallenge external/IntelNeuromorphicDNSChallenge
fi
pip install -q torch onnxruntime soundfile pyyaml speechmos pystoi
echo "N-DNS repo ready at $(pwd)/external/IntelNeuromorphicDNSChallenge"
echo "Test Set 1 (when available) goes to external/IntelNeuromorphicDNSChallenge/data/MicrosoftDNS_4_ICASSP/test_set_1/"
