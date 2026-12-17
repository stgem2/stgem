# Definition

The `TestSuiteGenerator` represent strategies used to generate and execute tests on a system under test, typically
within
specified resource or execution limits.

## Interface

All classes inherit from the abstract base class `TestSuiteGenerator`. The primary requirement for a heuristic class is
to
provide methods for setting up, stepping through, and finalizing test runs, as well as managing resource limits.

- **Attributes**:
    - *limit* (Limit): The `Limit` object defining the resource or execution limits.

- **Methods**:
    - `__init__(self, limit: Limit)`: Initializes the test heuristic with a limit.
    - `setup(self, seed=None)`: Abstract method to set up the heuristic, optionally with a seed.
    - `step(self) -> dict`: Abstract method to perform a single step of the heuristic.
    - `finalize_step(self, data: pd.DataFrame, step_result: dict)`: Abstract method to finalize the data after a step.
    - `finalize_run(self, data: pd.DataFrame)`: Abstract method to finalize the data after the run.
    - `run(self, quiet=False) -> pd.DataFrame`: Runs the heuristic until the limit is reached.
    - `run_n_replicas(cls, n_replicas: int, seed_generator=None, done=None, n_workers=1) -> tuple`: Runs multiple replicas
      of the heuristic in parallel.

## Class Inheritance

*Testsuitegenerator*

- *OfflineTestGeneration(Testsuitegenerator)*
- *ExploreExploitOneGoal(Testsuitegenerator)*
    - *ProbabilisticExploreExploitOneGoal(ExploreExploitOneGoal)*

### OfflineTestGeneration

- **Description**: Implements a test heuristic for offline test generation using a specified generator, focusing solely
  on generating tests without any goal-based exploitation.
- **Key Points**:
    - Tracks the system under test and the generator used for test generation.
    - Sets up the search space and generator, and generates tests within the specified limits.

### ExploreExploitOneGoal

- **Description**: Implements a test heuristic that explores and exploits to achieve a single goal.
- **Key Points**:
    - Uses separate generators for exploration and exploitation.
    - Defines a goal through a monitor and allocates resources for exploration and training.
    - The exploration budget `resources_for_exploration` is a proportion of the resources if it is a float in
      [0, 1] (`0.2`, `1.0`) and a number of tests if it is an int (`10`, `1`). A number of tests does not grow with
      the budget: `resources_for_exploration=10` explores with 10 tests whether the limit is 50 or 5000 tests, and
      it is counted in tests even when the limit is wall time. Note that `1` means one test and `1.0` means
      exploring all the time. Without an exploit generator, the explore generator is always used.
    - Tracks robustness and updates the search space with generated tests.
    - Trains the selected generator on the search space.

### ProbabilisticExploreExploitOneGoal

- **Description**: Extends *ExploreExploitOneGoal* by introducing a probabilistic selection mechanism for the generator.
  This introduces randomness in the selection between exploration and exploitation, which can help in avoiding local
  optima and improving search space coverage.
- **Key Points**:
    - Explores with probability `min_robustness + 0.05` (the lowest robustness seen so far), otherwise exploits: mostly
      exploration until a test comes close to falsifying the goal, mostly exploitation after that.
    - Ignores `resources_for_exploration` and `resources_for_training`; the exploit generator is trained each time it is
      selected.
