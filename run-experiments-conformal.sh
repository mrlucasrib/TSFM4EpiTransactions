#!/bin/bash
set -o pipefail
set -e
echo "Script PID: $$"

export MLFLOW_DISABLE_TELEMETRY=true
export MLFLOW_TRACING_ENABLED=false
export MLFLOW_RECORD_ENV_VARS_IN_MODEL_LOGGING=false
export MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING=false
export MLFLOW_AUTOLOGGING=false

export NEW_RELIC_MONITOR_MODE=false
export ELASTIC_APM_ENABLED=false
if [ -z "${local_artifacts}" ]; then
    local_artifacts="/home/lucasribeiro/TSACP/artifacts_conformal"
    mkdir -p ${local_artifacts}
fi
if [ -z "${data_path}" ]; then
    data_path="/home/lucasribeiro/data/processed_gluonts_w"
    mkdir -p ${data_path}
fi
if [ -z "${logs_trace_dir}" ]; then
    logs_trace_dir="/home/lucasribeiro/TSACP/logs_traces"
    mkdir -p ${logs_trace_dir}
fi

data_path="/home/lucasribeiro/data/processed_gluonts_w"
logs_trace_dir="/media/work/lucasribeiro/GitProjects/Ribeiro2026/logs_traces"
local_artifacts="/home/lucasribeiro/artifacts"

# List of parquet files
files=(
"CHAGBR"
"CHIKBR"
"COQUBR"
"DERMBR"
"ESQUBR"
"EXANBR"
"FMACBR"
"FTIFBR"
"HANSBR"
"HEPABR"
"LEIVBR"
"LERBR"
"LERDBR"
"LTANBR"
"MALABR"
"MENIBR"
"NTRABR"
"PFANBR"
"PNEUBR"
"SDTABR"
"SIFABR"
"SIFCBR"
"SIFGBR"
"TOXCBR"
"TOXGBR"
"TRACBR"
"VARCBR"
"ZIKABR"
"DENGBR"
)

# Define models and their configurations
declare -A models
models=(
    # ["lagllama"]="lagllama /models/lag-llama.ckpt"
    # ["auto_arima"]="baseline not-used"
    # ["naive"]="baseline not-used"
    # ["auto_ets"]="baseline not-used"
    # ["auto_theta"]="baseline not-used"
    # ["tinytimemixer-r1"]="ttms granite-timeseries-ttm-r1"
    # ["timesfm-1.0"]="timesfm timesfm-1.0"
    # ["moirai-base"]="moirai moirai-1.1-R-base"
    # ["moirai-moe-base"]="moirai moirai-moe-1.0-R-base"
    ["chronos-t5-base"]="chronos chronos-t5-base"
)

# Get model keys, store in variable and sort them
model_keys=($(for key in "${!models[@]}"; do echo "$key ${models[$key]}" | awk '{print $1, $2}' ; done | sort -k2,2 | awk '{print $1}'))

# Define context length and prediction length pairs
declare -a context_prediction_pairs=(
    # "24 12"
    # "48 12"
    "96 12"

)

# Loop through each model
previous_model_name=""
for model_key in "${model_keys[@]}"; do
    # Split model configuration into name and path
    read -r model_name model_path <<< "${models[$model_key]}"
    
    # If model name changes, clean up Docker containers and images
    if [[ "$model_name" != "$previous_model_name" && -n "$previous_model_name" ]]; then
        # docker rm $(docker ps -a -q --filter ancestor=${previous_model_name}:lucas) && docker rmi ${previous_model_name}:lucas
        # docker builder prune -f
        echo "Cleaned up Docker containers and images for model: $previous_model_name"
    fi
    echo "Building model: $model_name"
    docker build -t ${model_name}:lucas-cp --build-arg EXPERIMENT_PATH="experiment_${model_name}" . 2>&1 | tee "${logs_trace_dir}/build_logs_${model_name}.txt"
    echo "Processing model: $model_key"
    
    # Loop through each context length and prediction length pair
    for i in {1}; do
        for pair in "${context_prediction_pairs[@]}"; do
            read -r context_length prediction_length <<< "$pair"
            
            # Loop through each file
            for file in "${files[@]}"; do
            echo "Processing $file with $model_key (context_length=$context_length, prediction_length=$prediction_length)..." | tee -a "${logs_trace_dir}/errors_${model_key}_${file}.txt" | tee /dev/stdout
            docker run --gpus all -v ${data_path}:/data \
                    -v ${local_artifacts}:/artifacts \
                    -e PYTHONUNBUFFERED=1 \
                    -e LOG_LEVEL='DEBUG' \
                    --entrypoint python \
                    ${model_name}:lucas-cp \
                    -m experiment_conformal \
                    --experiment_name "${file}" \
                    --artifacts_path "/artifacts" \
                    --prediction_length "$prediction_length" \
                    --context_length "$context_length" \
                    --model_name "$model_key" \
                    --data_path "/data/${file}.parquet" \
                    --num_samples 20 \
                    --frequency "W" \
                    --model_path "$model_path" \
                    --predictor_module "experiment_${model_name}" \
                    2>"${logs_trace_dir}/errors_${model_key}_${file}.txt" \
                    1>"${logs_trace_dir}/stdout_${model_key}_${file}.txt" # || true
                echo "Completed $file with $model_key (context_length=$context_length, prediction_length=$prediction_length)"
                echo "-------------------"
            done
        done
    done    
    previous_model_name="$model_name"
done

# Final cleanup
# docker rm $(docker ps -a -q --filter ancestor=${previous_model_name}:lucas) && docker rmi ${previous_model_name}:lucas    
# docker builder prune -f