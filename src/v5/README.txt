////////// How to compile //////////
make clean
make all (or "make cpu" and "make gpu" separately)
./example_cpu (run this first to get updated cpu run time)
./example_gpu

////////// github flow //////////
//make changes in v5
something

// Stage and commit your changes
git add src/v5/
git commit -m "some message"

// Push your branch to GitHub
git push -u origin implement-v5

// Merge into main
git checkout main
git pull origin main
git merge implement-v5

////////////////////////////////
