export model_name="chronos"
export data_path="/home/lucasribeiro/data/processed_gluonts_w"
export local_artifacts="/home/lucasribeiro/TSACP/artifacts_to_paper"
export logs_trace_dir="/home/lucasribeiro/TSACP/logs_trace"
export model_key="chronos"
export model_path="chronos-t5-base"
export prediction_length="56"
export context_length="84"
export file="LEIVBR"

docker build -t ${model_name}:lucas-cp --build-arg EXPERIMENT_PATH="experiment_${model_name}" .


docker run --gpus all -v ${data_path}:/data \
                    -v ${local_artifacts}:/artifacts \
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
                    --predictor_module "experiment_chronos"


# docker run --gpus all -v ${data_path}:/data \
#                     -v ${local_artifacts}:/artifacts \
#                     -e LOG_LEVEL='DEBUG' \
#                     ${model_name}:lucas \
#                     --experiment_name "${file}" \
#                     --artifacts_path "/artifacts" \
#                     --prediction_length "$prediction_length" \
#                     --context_length "$context_length" \
#                     --model_name "$model_key" \
#                     --data_path "/data/${file}.parquet" \
#                     --num_samples 20 \
#                     --frequency "W" \
#                     --model_path "$model_path" \
#                     --predictor_module "experiment_baseline"