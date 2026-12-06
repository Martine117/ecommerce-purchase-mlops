#!/usr/bin/env bash
# Redeploy production so it reloads the champion, then check the live version with a real prediction.
set -euo pipefail
expected="$1"

curl -fsS -X POST "$RENDER_DEPLOY_HOOK" > /dev/null
for _ in $(seq 1 90); do
  live=$(curl -fs "$PROD_URL/model-info" | jq -r .model_version 2> /dev/null || true)
  [ "$live" = "$expected" ] && break
  sleep 10
done

curl -fs -X POST "$PROD_URL/predict" -H 'Content-Type: application/json' \
  -d '{"Month":"May","OperatingSystems":3,"Browser":2,"Region":1,"TrafficType":1,"VisitorType":"Returning_Visitor","Weekend":true}' \
  | tee out.json
test "$(jq -r .model_version out.json)" = "$expected" \
  || { echo "Live app does not serve version $expected; Render keeps the previous instance"; exit 1; }
echo "Production serves version $expected"