# Definition
Features represent the inputs and outputs when interacting with systems under test. They serve as a representation of the various measurable and controllable aspects of the system, capturing essential data points and facilitating analysis and manipulation.

## Interface
All classes inherit from the abstract base class `Feature` and follow the interface described below. This means they must include the attributes and methods defined below, some of which are already provided by the base class, while others need to be implemented by subclasses.

- **Attributes**:
  - `_name` (str): The name of the feature.
  - `_value` (any): The value of the feature.
- **Methods**:
  - `__init__(self, name="")`: Initializes the feature with an optional name.
  - `dimension`: Returns the dimension of the feature.
  - `range`: Returns the range of the feature.
  - `pack()`: Packs the feature into a vector (to be implemented by subclasses).
  - `unpack(value)`: Unpacks a vector into feature values (to be implemented by subclasses).
  - `set(value)`: Sets the feature value (to be implemented by subclasses).
  - `get()`: Returns the value of the feature.
  - `name`: Returns the name of the feature.

## Class Inheritance
`Feature()`
   - `FeatureVector(Feature)`
   - `RealVector(Feature)`
      - `SignalRepresentation(RealVector)`
         - `PiecewiseConstantSignal(SignalRepresentation)`
            - `BoundedPiecewiseConstantSignal(PerPointRanges, PiecewiseConstantSignal)`
         - `PiecewiseLinearSignal(SignalRepresentation)`
   - `Signal(Feature)`
   - `Real(Feature)`

### RealVector
- **Description**: This class represents a feature that is a vector of real numbers.
- **Key Points**:
  - It includes additional attributes like dimension, minimum value, and maximum value.
  - It can pack and unpack values to and from a normalized range.
  - It supports setting values with optional clipping to a specified range.

### Signal
- **Description**: This class represents a raw signal, which is a real-valued function of time.
- **Key Points**:
  - It includes attributes like minimum and maximum values, and sampling period.
  - Unlike other features, a raw signal cannot be packed or unpacked.
  - It supports setting values and optionally clipping them to a specified range.

### Real
- **Description**: This class represents a real number (float) feature.
- **Key Points**:
  - It includes attributes for minimum and maximum values and supports clipping.
  - It can pack and unpack values to and from a normalized range.
  - It supports setting values with optional clipping to a specified range.

### FeatureVector
- **Description**: This class represents a collection of features.
- **Key Points**:
  - A feature vector can contain multiple features or features vectors, each with its own name and value.
  - It supports operations like packing and unpacking, merging with other feature vectors, and converting to different formats (list, dictionary).
  - It provides convenient methods for accessing and setting feature values using both dot notation and bracket notation.
  - It ensures that all features are unique and instances of the `Feature` class.

### SignalRepresentation
- **Description**: This class is a base for signal representations that can be synthesized into signals.
- **Key Points**:
  - It includes attributes for control points and supports clipping.
  - It defines a method `synthesize_signal` that needs to be implemented by subclasses to generate signals from control points.

### PiecewiseConstantSignal
- **Description**: This class represents a piecewise constant signal.
- **Key Points**:
  - It is a type of `SignalRepresentation` that uses control points to define segments of constant value over time.
  - It includes attributes like piece durations and sampling period.
  - It provides a method to synthesize a piecewise constant signal from control points.

### BoundedPiecewiseConstantSignal
- **Description**: A piecewise constant signal with a separate range for each piece.
- **Key Points**:
  - `min_value` and `max_value` are scalars or one value per piece; a piece with equal minimum and maximum is fixed.
  - Each piece is packed relative to its own range, so every test generator stays within the per-piece ranges.
  - `range` is the envelope of the per-piece ranges; `min_values`, `max_values` and `point_ranges` give the ranges per piece.
  - The `PerPointRanges` mixin adds per-component ranges to any `SignalRepresentation`. See *Shaping input signals*.

### Real
- **Description**: This class represents a real number (float) feature.
- **Key Points**:
  - It includes attributes for minimum and maximum values and supports clipping.
  - It can pack and unpack values to and from a normalized range.
  - It supports setting values with optional clipping to a specified range.
