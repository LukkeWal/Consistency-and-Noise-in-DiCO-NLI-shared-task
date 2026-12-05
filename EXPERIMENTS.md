# Experiment plans
Document which settings you want to run in an experiment to compare results

### baseline
- baseline

this sets the precedence of how many epochs we will have in a run, and how many hyperband tune trials
### learned consistency
- cumulative JSD consistency loss
- percentual JSD consistency loss
### decompose
- baseline with decompose
#### less important but interesting
- learned consistency cumulative with decompose
- learned consistency percentual with decompose
### models
- all of the above on all 4 encoder models
- all of the above on all 4 decoder models

## total runs
currently this would mean a total of 6x4 + 6x4 = 48 total runs