#!/usr/bin/env bash
# Start the app image for a registry model and check it serves the expected champion version.
set -euo pipefail
model_name="$1"
expected="$2"

docker build -t app:verify .
docker rm -f app > /dev/null 2>&1 || true
docker run -d --name app -p 8000:8000 \
  -e MLFLOW_TRACKING_URI -e MLFLOW_TRACKING_USERNAME -e MLFLOW_TRACKING_PASSWORD \
  -e MODEL_NAME="$model_name" app:verify
for _ in $(seq 1 60); do curl -fs http://127.0.0.1:8000/ready > /dev/null && break; sleep 3; done
curl -fs http://127.0.0.1:8000/ready > /dev/null || { docker logs app; exit 1; }

curl -fs -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"Month":"May","OperatingSystems":3,"Browser":2,"Region":1,"TrafficType":1,"VisitorType":"Returning_Visitor","Weekend":true}' \
  | tee out.json
test "$(jq -r .model_version out.json)" = "$expected" || { echo "Expected version $expected"; exit 1; }
echo "Serving $model_name version $expected"