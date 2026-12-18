# `stgem`: System Testing Using Generative Models

`stgem` (System Testing with Generative Models) is a software library for developing falsification and test generation tools for cyber-physical systems, supporting for search,  generative model, and LLM based falsification algorithms.  `stgem` provides ready-made adapters for systems described as Matlab and Simulink models, FMU models, Gymnasium environments, and Apros models.

This repository contains `stgem` implementing the API Version 2. 

Development of `stgem` takes place here on GitHub: please report issues and send pull requests to [github.com/stgem2/stgem](https://github.com/stgem2/stgem). Until December 2026 the project was hosted at [gitlab.abo.fi/stc/stgem2](https://gitlab.abo.fi/stc/stgem2), where its earlier merge requests and discussions remain archived; the commit history is the same in both.

# Getting started

The [INSTALLATION.md](INSTALLATION.md) file describes how to set up `stgem`.  After installation, use the `generate-docs.sh` script to build `stgem` documentation, available in the [docs](docs) folder.

Please refer to the [demo](demo) folder for a demonstration on how to setup a system under test, use `stgem` in conjunction with a test generator to search for inputs that violate a specified safety requirements and subsequently how to analyze the results. 

# To know more 

You can read the following article describing the `stegm` library:

- Ivan Porres, Jarkko Peltomäki, Valentin Soloviev, Erik Wihlman, Jesper Winsten, `stgem`: A software library to develop falsification and test generation tools for cyber-physical systems using generative models, Science of Computer Programming, Volume 252, 2026, 103412, [DOI](https://doi.org/10.1016/j.scico.2025.103412).

The following text contains a list of different algorithms and applications developed using `stgem`.

## OGAN: Requirement falsification algorithm using online GANs

OGAN is an algorithm for automatic requirement falsification of cyber-physical systems where system inputs and outputs are represented as piecewise constant signals over time while requirements are expressed in signal temporal logic. The OGAN algorithm works by training a generative machine learning model to produce such counterexamples. It executes tests offline and does not require any previous model of the system under test. We evaluate OGAN using the ARCH-COMP benchmark problems, and the experimental results show that generative models are a viable method for requirement falsification. OGAN can be applied to new systems with little effort, has few requirements for the system under test, and exhibits state-of-the-art CPS falsification efficiency and effectiveness.

 Algorithm description:

- J. Peltomäki, I. Porres.
  Requirement falsification for cyber-physical systems using generative models.
  Autom. Softw. Eng 32(33) (2025).
  [DOI](https://doi.org/10.1007/s10515-025-00503-x),
  [Preprint](https://arxiv.org/abs/2310.20493).
  The code specific for this paper is available [here](https://gitlab.abo.fi/stc/experiments/ogan).

Benchmark:

- C. Menghi, P. Arcaini, W. Baptista, G. Ernst, G. Fainekos, F. Formica, S. Gon, T. Khandait, A. Kundu, G. Pedrielli, J.
  Peltomäki, I. Porres, R. Ray, M. Waga, Z. Zhang.
  ARCH-COMP 2023 category report: Falsification.
  Proceedings of 10th International Workshop on Applied Verification of Continuous and Hybrid Systems, ARCH23.
  EPiC Series in Computing, Vol. 96, 151-169 (2023).
  [DOI](https://doi.org/10.29007/6nqs).
 

## WOGAN: An algorithm for critical test generation using Online Wasserstein GANs

Existing methods  requirement falsification methods often focus on finding a single input that is a counterexample to system correctness. In contrast, WOGAN aims to create test generators that can produce multiple and diverse counterexamples for a single requirement. Several counterexamples expose system failures in varying input conditions and support the root cause analysis of the faults. WOGAN  works by training iteratively a Wasserstein generative adversarial network that models the target distribution of the uniform distribution on the set of counterexamples. The training is performed online without the need for a previous model or dataset. Experimental results show that WOGAN is a viable method to produce test generators automatically and that these test generators can generate multiple and diverse counterexamples for the runtime verification of cyber-physical systems.

 Algorithm description:

 - J. Peltomäki, F. Spencer, I. Porres.
  Wasserstein generative adversarial networks for online test generation for cyber physical systems.
    The 15th Intl. Workshop on Search-Based Software Testing, SBST 2022 (2022).
    [DOI](http://dx.doi.org/10.1145/3526072.3527535),
    [Preprint](https://arxiv.org/abs/2205.11064).

- J. Peltomäki, I. Porres.
  Learning test generators for cyber-physical systems (2024), submitted.
  [Arxiv](http://arxiv.org/abs/2410.03202)

Benchmarks and applications:

- J. Peltomäki, F. Spencer, I. Porres.
  WOGAN at the SBST 2022 CPS tool competition.
  The 15th Intl. Workshop on Search-Based Software Testing, SBST 2022 (2022).
  [DOI](http://dx.doi.org/10.1145/3526072.3527522),
  [Preprint](http://arxiv.org/abs/2205.11060). Related presentation videos [here](https://youtu.be/Vwxu6TtzBYs?t=8349) ([slides](www/talks/sbst2022_talk.pdf))
      and [here](https://youtu.be/Vwxu6TtzBYs?t=24952) ([slides](www/talks/sbst2022_tool_talk.pdf)).

- J. Winsten, I. Porres.
  WOGAN at the SBFT 2023 tool competition - Cyber-physical systems track.
  The 16th Intl. Workshop on Search-Based and Fuzz Testing, SBFT 2023 (2023).
  [DOI](https://doi.org/10.1109/SBFT59156.2023.00009),
  [Preprint](www/articles/wogan-sbft2023-competition-preprint.pdf). Related presentation video [here](https://www.youtube.com/watch?v=EF13eiidhA0) ([slides](www/talks/sbft2023_tool_talk.pdf))

- J. Winsten, V. Soloviev, J. Peltomäki, I. Porres.
  Adaptive test generation for unmanned aerial vehicles using WOGAN-UAV.
  The 17th Intl. Workshop on Search-Based and Fuzz Testing, SBFT 2024 (2024).
  [DOI](https://doi.org/10.1145/3643659.3648603).
  The code specific for this paper is available [here](https://gitlab.abo.fi/stc/experiments/wogan-uav).

- T. Khandait, F. Formica, P. Arcaini, S. Chotaliya, G.
  Fainekos, A. Hekal, A. Kundu, E. Lew, M. Loreti, C.
  Menghi, L. Nenzi, G. Pedrielli, J. Peltomäki, I. Porres,
  R. Ray, V. Soloviev, E. Visconti, M. Waga, Z. Zhang.
  ARCH-COMP 2024 category report: Falsification.
  Proceedings of 11th International Workshop on Applied Verification of Continuous and Hybrid Systems, ARCH24.
  EPiC Series in Computing, Vol. 103, 122-144 (2024).
  [DOI](https://doi.org/10.29007/hgfv).
  The code specific for this paper is available [here](https://gitlab.abo.fi/stc/experiments/arch-comp-2024).


## GLLMPro: A falsification algorithm using LLMs

This GLLMPro uses a Large Language Model to generate
candidate inputs for falsification. Admission gates ensure that only valid candidate inputs are considered for execution. We evaluate this approach on 19 falsification requirements from the ARCH-COMP 2024 CPS benchmark and on five synthetic
problems. Overall, GLLMPro  performs best on problems where the requirement and SUT interface expose useful candidate
hypotheses that the LLM can exploit before robustness-feedback search is needed. To our knowledge,
this use of semantic context cues for candidate input proposal is not supported by other existing robustness-guided
falsification methods.

- A. Kaya, I. Porres.
  On the Role of Large Language Models in Robustness-Guided Requirement Falsification.  Proceedings of the International Symposium on Software Testing and Analysis ISSTA 2026. To appear.

See the [GLLMPro configuration guide](stgem/testsuitegenerator/gllmpro/README.md)
for supported presets, custom endpoints, credentials and Ollama configuration.

##  Falsification of multiple requirements

The following algorithms explore how to validate multiple requirements for cyber-physical systems efficiently.

- J. Peltomäki, I. Porres.
  Falsification of multiple requirements for cyber-physical systems using online generative adversarial networks and multi-armed bandits.
  The 6th. Intl. Workshop on Testing Extra-Functional Properties and Quality Characteristics of Software Systems, ITEQS 2022 (2022). [DOI](http://dx.doi.org/10.1109/ICSTW55395.2022.00018). [Preprint](http://arxiv.org/abs/2205.11057).
  
- J. Peltomäki, J. Winsten, M. Methais, I. Porres.
  Testing cyber-physical systems with explicit output coverage.
  Proceedings of International Conference on Software Testing, Verification and Validation Workshops, ICSTW 2024 (2024). [DOI](https://doi.org/10.1109/ICSTW60967.2024.00036). The code specific for this paper is available [here](https://gitlab.abo.fi/stc/experiments/stgem_output_coverage).
  
- J. Winsten, I. Porres.
  Unified Search for Multi-requirement Falsification for Cyber-Physical Systems. Proceedings of International Conference on Software Testing, Verification and Validation Workshops, ICSTW 2025 (2025). [DOI](https://ieeexplore.ieee.org/document/10962525). The code specific for this paper is available [here](https://gitlab.abo.fi/stc/experiments/multi-requirement-falsification).

##  Continuos falsification using transfer learning

CF-OGAN is  method for requirement conformance falsification for cyber-physical systems developed in a continuous
integration setting, where software is validated repeatedly as new
system revisions become available. For this, CF-OGAN uses transfer knowledge across successive system
revisions. CF-OGAN reuses neural network weights, adds small
adaptation layers for new revisions, and gradually reduces
random exploration as the model learns from individual revisions.
Experimental results suggest that cross-revision knowledge
transfer can substantially improve both effectiveness and efficiency
in continuous requirement falsification pipelines for cyber-physical
systems

- J. Winsten, I. Porres. Continuous Requirement Conformance Falsification
for Cyber-Physical Systems via Cross-Revision Knowledge Transfer. International Conference on Software Testing, Verification and Validation ICST 2026. To appear. The code specific for this paper is available [here](https://zenodo.org/records/18863268).

## Distributed Falsification and Critical Test Generation

This work implement different distributed algorithms for Critical Test Generation (CTG). CTG subsumes the problems of requirement falsification and scenario generation, two important methods for safety validation of cyber-physical systems. We explore different strategies to parallelize and distribute a CTG algorithm based on generative models for test generation. By leveraging the sampling flexibility of generative models, our designs scale from synchronous to fully asynchronous distribution while maintaining test diversity. To ensure practical deployment across environments, the solution also considers scalability, data security, and compatibility with different systems under test through an implementation-agnostic architecture supporting both PaaS and SaaS infrastructures. Experiments show that all distributed CTG variants outperform the sequential baseline in both efficiency and effectiveness. Among them, the fully asynchronous variant delivers the best results, combining fast execution with broad falsification capability. These results highlight the practical and generalizable potential of distributed CTG algorithms for testing complex systems in large-scale settings.

- A. Kaya, I. Porres.
 Distributed Critical Test Generation for Cyber-Physical Systems. Proceedings of International Conference on Testing Software and Systems, ICTSS 2025. [DOI](https://doi.org/10.1007/978-3-032-05188-2_8).


# Contact us

`stgem` is developed at [Åbo Akademi University](https://www.abo.fi). Contact Ivan Porres ivan.porres@abo.fi for more information.
