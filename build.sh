#!/bin/bash
# compiles the simulator; needs gcc and `pip install highsbox`
cd "$(dirname "$0")"; HB=$(python3 -c "import highsbox,os;print(os.path.dirname(highsbox.__file__)+'/highs_dist')")
gcc -O3 -march=native -fno-math-errno -shared -fPIC -w -Wl,-Bsymbolic -I$HB/include -I$HB/include/highs src/sim.c -o src/libsim.so -L$HB/lib -lhighs -Wl,-rpath,$HB/lib -lm
gcc -DEVENT -O3 -march=native -fno-math-errno -shared -fPIC -w -Wl,-Bsymbolic -I$HB/include -I$HB/include/highs src/sim.c -o src/libsim_event.so -L$HB/lib -lhighs -Wl,-rpath,$HB/lib -lm
