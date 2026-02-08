#!/bin/bash
set -e
huggingface-cli download --repo-type model --cache-dir /root/.cache/huggingface --local-dir /models/flowstate ibm-granite/granite-timeseries-flowstate-r1

