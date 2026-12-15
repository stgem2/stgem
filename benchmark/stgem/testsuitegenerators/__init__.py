"""The falsification test suite generators of the benchmark, one module each.

Every module registers its test suite generator with benchmark.stgem.testsuitegenerator.testsuitegenerator, and a
module that builds a stgem test generator registers the builder with
benchmark.stgem.testsuitegenerator.generator. The harness imports every module of this
package, so a new test suite generator is a new module here: nothing else changes.

In stgem, test generators and test suite generators do not combine freely:
only ExploreExploitOneGoal and ProbabilisticExploreExploitOneGoal take any
test generator. ExploreExploit builds those from options; the *_TSG presets
run the suite generators that create their own generator (OGAN, WOGAN,
CFOGAN).
"""
