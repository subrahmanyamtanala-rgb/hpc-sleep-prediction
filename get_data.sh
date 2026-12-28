# Workload logs (Parallel Workloads Archive, https://www.cs.huji.ac.il/labs/parallel/workload/), via the RLScheduler repository
set -e
mkdir -p data
git clone --depth 1 https://github.com/DIR-LAB/deep-batch-scheduler.git _dbs
for f in SDSC-BLUE-2000-4.2-cln HPC2N-2002-2.2-cln CTC-SP2-1996-3.1-cln ANL-Intrepid-2009-1 SDSC-SP2-1998-4.2-cln PIK-IPLEX-2009-1; do cp _dbs/data/$f.swf data/; done
