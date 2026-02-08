# Data Extractor

This folder contains scripts to extract raw data from SINAN and save the processed data in selected folders.

## Running the Extractor

To run the extractor, ensure you have Docker installed and build the image using the following commands:

```sh
cd sinan_extractor
docker build -t sinan:latest .
```

To execute the extractor, use the following command:

```sh
export data_path="$HOME/data"
export local_artifacts="$HOME/data"
export PYSUS_CACHEPATH=/data/raw

nohup docker run -v ${data_path}:/data -v ${local_artifacts}:/artifacts -e PYSUS_CACHEPATH="/data/raw" sinan:latest \
    --path=/data --frequency W --max-consecutive-zeros 16 --min-window-size 48 > sinan.out.log 2>&1 &
```