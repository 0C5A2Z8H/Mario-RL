# Sourced by the batch launchers. Wait for both jobs even if one fails.
run_dqn_pair() {
    local config=$1 first=$2 second=$3 first_pid second_pid failed=0
    shift 3
    python -m src.training.train_dqn --config "$config" --seed "$first" "$@" &
    first_pid=$!
    python -m src.training.train_dqn --config "$config" --seed "$second" "$@" &
    second_pid=$!
    wait "$first_pid" || failed=1
    wait "$second_pid" || failed=1
    return "$failed"
}
