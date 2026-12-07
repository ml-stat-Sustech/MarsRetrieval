#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
  printf 'Usage: %s <task1|task2|task3> <model_config> [main.py options]\n' "$0" >&2
  exit 2
fi

task=$1
model_config=$2
shift 2

case "$task" in
  task1) task_config=PairedVLRetrieval ;;
  task2) task_config=LandformRetrieval ;;
  task3) task_config=GlobalGeoLocalization ;;
  *) printf 'Unknown task: %s\n' "$task" >&2; exit 2 ;;
esac

args=(--task_config "$task_config" --model_config "$model_config" --exp_name main_exp)

if [[ "$task" != task3 ]]; then
  python main.py "${args[@]}" --query_mode text "$@"
  exit
fi

# Pre-build the Task 3 database in parallel when multiple GPUs are visible.
if [[ "$model_config" != Seed16Embedding && -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  nproc=$(( $(printf '%s' "$CUDA_VISIBLE_DEVICES" | tr -cd ',' | wc -c) + 1 ))
  if (( nproc > 1 )); then
    db_args=()
    extra=("$@")
    for (( i=0; i<${#extra[@]}; i++ )); do
      case "${extra[i]}" in
        --batch_size_database|--db_dir|--delta_degree|--model_name|--pretrained|--resume_post_train|--image_encoder_type)
          if (( i + 1 < ${#extra[@]} )); then
            db_args+=("${extra[i]}" "${extra[i+1]}")
            (( i += 1 ))
          fi
          ;;
        --batch_size_database=*|--db_dir=*|--delta_degree=*|--model_name=*|--pretrained=*|--resume_post_train=*|--image_encoder_type=*)
          db_args+=("${extra[i]}")
          ;;
      esac
    done
    export TORCH_DISTRIBUTED_TIMEOUT=${TORCH_DISTRIBUTED_TIMEOUT:-86400}
    torchrun --nproc_per_node="$nproc" build_geo_db.py "${args[@]}" --text_encoder_type none "${db_args[@]}"
  fi
fi

for query_mode in text image; do
  for query_text in alluvial_fans glacier-like_form landslides pitted_cones yardangs; do
    query_args=(--query_mode "$query_mode" --query_text "$query_text")
    if [[ "$query_mode" == image ]]; then
      query_args+=(--query_images "${IMAGE_QUERY_DIR:-data/global_geolocalization/dataset/image_queries}/$query_text")
    fi
    python main.py "${args[@]}" "${query_args[@]}" "$@"
  done
done
