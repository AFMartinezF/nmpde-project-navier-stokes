#!/bin/bash
# Runs the strong or the weak scaling, jobs/strong.pbs and jobs/weak.pbs call it in the container
# Usage: scaling.sh strong|weak output_dir [SETTING=value ...]
# The code is not modified, it only runs the benchmark programs with different inputs

TEST=$1
OUTDIR=$2
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"

# Settings, edit them here to try other cases
DT=0.01

# Strong scaling, the same mesh with more processes
STRONG_PROCESSES="1 2 4 8 16 32"
MESH_2D=mesh_2D_coarse_0.015_fine_0.005.msh
MESH_3D=mesh_3D_coarse_0.06_fine_0.03.msh
STEPS_2D=50
STEPS_3D=20

# Folder with the serial code, it measures T* with the same mesh and steps
SERIAL="$PROJECT/../nmpde-serial"

# Weak scaling, processes:mesh, each mesh has 4 times more cells than the previous one
WEAK_CASES="1:0.03_fine_0.01 4:0.015_fine_0.005 16:0.0075_fine_0.0025"
STEPS_WEAK=20

# The settings can also be replaced from the command line, useful for short tests
for setting in "${@:3}"; do declare "$setting"; done

source /u/sw/etc/profile.d/mk.sh && module load gcc-glibc dealii
export OMP_NUM_THREADS=1
status=0

# Compile the code of a folder, nothing happens if it is already up to date
compile(){
  cmake -S "$1" -B "$1/build" > /dev/null && make -C "$1/build" -j4 benchmark benchmark_3d
}

# Print the physical cores that nobody else is using, other jobs can run in the same node
# It measures how busy each cpu is during 2 seconds, a core is free if all its cpus are free
free_cores(){
  { grep '^cpu[0-9]' /proc/stat; sleep 2; grep '^cpu[0-9]' /proc/stat; } |
    awk '{ total = 0; for (i = 2; i <= 9; i++) total += $i; idle = $5 + $6; cpu = substr($1, 4)
           if (!(cpu in t)) { t[cpu] = total; w[cpu] = idle }
           else if (total > t[cpu]) print cpu, 1 - (idle - w[cpu]) / (total - t[cpu]) }' |
    while read -r cpu busy; do
      echo "$cpu $busy $(cat /sys/devices/system/cpu/cpu$cpu/topology/thread_siblings_list)"
    done |
    awk '!($3 in core) { core[$3] = $1; order[++n] = $3 }
         $2 > 0.2 { used[$3] = 1 }
         END { for (i = 1; i <= n; i++) if (!(order[i] in used)) print core[order[i]] }'
}

# Run a program, each process stays in its own core
# It writes in the local disk of the node, the home disk is slow and changes the times
run(){ # program, mesh, steps, processes, log file
  if [ "$4" -gt "${#CORES[@]}" ]; then
    echo "Skipping $(basename "$5"), $4 processes need more free cores"
    status=1
    return
  fi
  local dir="$LOCAL/$(basename "$5" .log)"
  mkdir -p "$dir" "$(dirname "$5")" && cd "$dir" || exit 1
  CORES_LIST="${CORES[*]}" mpirun -n "$4" --bind-to none bash -c '
    cores=($CORES_LIST); exec taskset -c ${cores[$OMPI_COMM_WORLD_RANK]} "$@"' _ \
    "$1" "$PROJECT/mesh/$2" "$DT" "$3" > log.txt 2>&1
  local code=$?
  [ $code -eq 0 ] || status=1
  cp log.txt "$5"
  [ -f forces.csv ] && cp forces.csv "${5%.log}-forces.csv"
  cd "$PROJECT" && rm -r "$dir"
  echo "$(basename "$5"), exit status $code, $(grep 'Total wallclock' "$5" | grep -oE '[0-9.e+]+s')"
}

compile "$PROJECT" || exit 1
echo "Parallel code: $(git -C "$PROJECT" log -1 --format='%h %s')"

LOCAL=$(mktemp -d /tmp/ns-scaling-XXXXXX)
trap 'rm -rf "$LOCAL"' EXIT
CORES=($(free_cores))
echo "${#CORES[@]} free physical cores: ${CORES[*]}"

if [ "$TEST" = strong ]; then
  # Without the serial code the plots have only the speedup against the parallel code with 1 process
  serial_ready=false
  if [ -d "$SERIAL/src" ] && compile "$SERIAL"; then
    serial_ready=true
    echo "Serial code: $(git -C "$SERIAL" log -1 --format='%h %s')"
  else
    echo "Warning, no serial code in $SERIAL, T* is not measured"
  fi

  for case in "2D benchmark $MESH_2D $STEPS_2D" "3D benchmark_3d $MESH_3D $STEPS_3D"; do
    read -r dim program mesh steps <<< "$case"
    echo "Strong scaling in $dim, $mesh, $steps steps"
    if $serial_ready; then
      run "$SERIAL/build/$program" "$mesh" "$steps" 1 "$OUTDIR/$dim/strong-serial.log"
    fi
    for n in $STRONG_PROCESSES; do
      run "$PROJECT/build/$program" "$mesh" "$steps" "$n" "$OUTDIR/$dim/strong-n$n.log"
    done
  done
elif [ "$TEST" = weak ]; then
  echo "Weak scaling in 2D, $STEPS_WEAK steps"
  for case in $WEAK_CASES; do
    n=${case%%:*}
    run "$PROJECT/build/benchmark" "mesh_2D_coarse_${case#*:}.msh" "$STEPS_WEAK" "$n" \
      "$OUTDIR/2D/weak-n$n.log"
  done
else
  echo "Usage: $0 strong|weak output_dir"
  exit 1
fi

exit $status
