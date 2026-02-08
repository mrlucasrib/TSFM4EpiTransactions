#!/bin/bash
set -e
huggingface-cli download --repo-type model --cache-dir /root/.cache/huggingface --local-dir /models/chronos-2 amazon/chronos-2
huggingface-cli download --repo-type model --cache-dir /root/.cache/huggingface --local-dir /models/chronos-2-small autogluon/chronos-2-small
huggingface-cli download --repo-type model --cache-dir /root/.cache/huggingface --local-dir /models/chronos-2-synth autogluon/chronos-2-synth
