#!/bin/bash
# Capacity of the fan-out query on the Pi (capacity_test.py's run step without docker): one worker, T threads.
set -u
cd ~/adaptive
export PATH=$HOME/adaptive/venv/bin:$PATH
OUT=results/capacity
mkdir -p $OUT
for t in "$@"; do
  cat > $OUT/topology_$t.yaml <<YAML
workers:
  - host: "localhost:8080"
    data_address: "localhost:9090"
    max_operators: 10000
    config:
      worker:
        total_memory_in_bytes: 1610612736 # 1.5 GiB, half of it unpooled (the Pi has 3.7 GiB)
        unpooled_memory_fraction: 0.5
        query_engine:
          number_of_worker_threads: $t
allow_source_placement:
  - "localhost:8080"
allow_sink_placement:
  - "localhost:8080"
YAML
  wd=$HOME/adaptive/wd_capacity_t$t
  rm -rf $wd; mkdir -p $wd
  echo "threads=$t start $(date -Is) throttled=$(vcgencmd get_throttled)"
  bin/systest -t data/capacity/capacity_k8.test --data $HOME/adaptive/data --workingDir $wd \
    --clusterConfig $OUT/topology_$t.yaml --ignoreDisableConfigFile --sequential -b --benchmark-rounds 1 \
    --query-timeout 3600 > $OUT/stdout_t$t.txt 2>&1
  echo "threads=$t exit $? end $(date -Is) throttled=$(vcgencmd get_throttled) temp=$(vcgencmd measure_temp)"
  cp $(find $wd -name BenchmarkResults.json | head -1) $OUT/bench_t$t.json 2>/dev/null
  grep -E "passed|FAIL" $OUT/stdout_t$t.txt | cut -c1-200
done
