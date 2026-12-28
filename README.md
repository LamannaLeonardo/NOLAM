# Action Model Learning from Noisy Traces: a Probabilistic Approach
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

This repository contains the official code of the Noisy Offline Learning of Action Models ([NOLAM](https://doi.org/10.1609/icaps.v34i1.31493)) algorithm.


### Installation
```
pip install nolam
```

### Example usage
```
from nolam.algorithm.Learner import Learner
learner = Learner()
model = learner.learn('path/to/domain.pddl', ['path/to/trace0', 'path/to/trace1'])
print(model)
print(learner.noise)  # observation noise estimated from the traces
```
If the observation noise is known, it can be provided through the `e` argument:
```
model = Learner().learn('path/to/domain.pddl', ['path/to/trace0', 'path/to/trace1'], e=0.1)
```

## Custom domain learning

The NOLAM algorithm can be run for learning from traces with noisy states with an observation noise varying from 0 to 1. 
For running NOLAM on a custom domain, you need to provide an input domain file `'path/to/domain.pddl'`, a 
list of plan trace files `['path/to/trace0', 'path/to/trace1', etc.]`, and optionally the observation noise `e`. 
Ties among equally likely hypotheses are broken at random, with a seed that can be set through the `seed` 
argument of `learn` (123 by default). 
The input planning domain must contain the predicates, object types, and operator signatures. Note NOLAM does not 
yet exploit input knowledge in terms of preconditions and effects, hence providing such input domain knowledge 
does not currently affect the learning process. NOLAM can learn a planning domain from 
plan traces of different environments (e.g. it is possible to learn a planning domain from small environments 
and exploit the learned domain in large environments). 


### Noise estimation

When `e` is not provided, NOLAM estimates it from the traces. An action can only change the atoms whose objects are 
all among its arguments (or are domain constants), hence any other change observed in the traces is noise. The noise 
is the maximum likelihood estimate over the observations of every atom between the actions that can change it. 
The estimate assumes that:
- the noise is lower than 0.5, since a noise `e` and a noise `1 - e` cannot be distinguished. Estimates close to 0.5 
are unreliable, and raise a warning;
- literals are flipped independently and with the same probability;
- trace states specify both positive and negative literals. If only some of the negative literals are specified, the 
noise is underestimated, and should be provided through `e`.


## Citations
If you find this repository useful, please consider citing the related paper.
```
@article{lamanna2024action,
  title={Lifted Action Models Learning from Partial Traces},
  author={Lamanna, Leonardo and Serafini, Luciano},
  booktitle={Proceedings of the International Conference on Automated Planning and Scheduling},
  volume={34},
  pages={342--350},
  year={2024}
}
```

## License
This project is licensed under the MIT License - see the [LICENSE](/LICENSE) file for details.
