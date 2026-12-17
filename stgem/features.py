import copy

import numpy as np

from stgem.exceptions import FeatureNotFoundError


class Feature:
    """Base class for the feature."""

    def __init__(self, name=""):
        """Initialize a Feature object.

        Args:
            name (str, optional): The name of the feature. Default is an empty string.
        """

        self._name = name
        self._value = None

    @property
    def dimension(self):
        """Return the dimension of the feature. This can be extended in more specific subclasses."""
        return 1

    @property
    def range(self):
        """Return the range of the feature. This can be extended in more specific subclasses."""
        return None

    def pack(self):
        """
        Pack self into a vector of length self.dimension of reals in the interval [-1, 1].

        Raises:
            NotImplementedError: This method should be implemented by subclasses.
        """

        raise NotImplementedError

    def unpack(self, value):
        """
        Unpack an array of length self.dimension of reals in the interval [-1, 1] and set the unpacked values as feature values.

        Args:
            value (array-like): The array of values to unpack.

        Raises:
            NotImplementedError: This method should be implemented by subclasses.
        """

        raise NotImplementedError

    def set(self, value):
        """
        Set the value of the feature.

        This method must be specifically implemented in more concrete subclasses depending on the structure of the feature.

        Args:
            value (any): The value to set for the feature.

        Raises:
            NotImplementedError: This method should be implemented by subclasses.
        """
        raise NotImplementedError

    def get(self):
        """
        Get the value of the feature.

        Returns:
            any: The value of the feature.
        """
        return self._value

    @property
    def name(self):
        """Return the name of the feature."""
        return self._name


class FeatureVector(Feature):
    """A collection of features"""

    def __init__(self, name="", values=None, features=None):
        """
        Initialize the FeatureVector feature.

        Args:
            name (str, optional): The name of the feature vector. Default is an empty string.
            values (iterable, optional): The initial values for the features. Default is None.
            features (list of Feature): A list of Feature objects to be included in the feature vector. Must not be None.

        Raises:
            AssertionError: If features are not provided or are not instances of Feature, or if feature names are not unique.
        """

        super().__init__(name)

        # Ensure features are provided and they are instances of Feature class
        assert features is not None
        assert all(isinstance(f, Feature) for f in features), "Incorrect feature type"
        assert len(features) == len({f._name for f in features}), "Feature names should be unique"

        self._features = features

        if values is not None:
            # Set feature values based on the given values.
            self.set(values)

    @property
    def features(self):
        """
        Return a list of feature objects from self.

        Returns:
            list: The list of feature objects.
        """
        return self._features

    @property
    def names(self):
        """
        Return the feature names in order.

        Returns:
            list: The list of feature names.
        """

        return [f._name for f in self._features]  # pylint: disable=protected-access

    def feature(self, name: str) -> Feature:
        """
        Returns the feature with the given name.

        Args:
            name (str): The name of the feature to retrieve.

        Returns:
            Feature: The feature object with the specified name.

        Raises:
            ValueError: If the feature name is not a string.
            FeatureNotFoundError: If the feature with the given name is not found.
        """

        if not isinstance(name, str):
            raise ValueError("Feature names should be strings.")

        ns = name.split(".")
        try:
            idx = self.names.index(ns[0])
            if len(ns) > 1:
                return self._features[idx].feature(".".join(ns[1:]))
            return self._features[idx]
        except ValueError as exc:
            raise FeatureNotFoundError(name) from exc

    @property
    def ranges(self):
        """Return the ranges of all features as a dictionary."""
        return {f._name: f.range for f in self._features}  # pylint: disable=protected-access

    @property
    def dimension(self):
        """Return the dimension of self which is the dimension of the corresponding flattened vector."""

        return sum(c.dimension for c in self._features)

    def __len__(self):
        """Return the number of features."""
        return len(self._features)

    def __iter__(self):
        """Return an iterator over the features."""
        return iter(self._features)

    def __str__(self):
        """Return a string representation of the feature vector."""
        return f"FeatureVector('{self._name}', " + ", ".join(str(f) for f in self._features) + ")"

    def __call__(self, name=""):
        """Return a copy of the current feature vector"""

        return FeatureVector(name=name, features=copy.deepcopy(self._features))

    def __contains__(self, key):
        """
        Checks if a feature with the given name exists in the feature vector.

        Args:
            key (str): The name of the feature to check.

        Returns:
            bool: True if the feature exists, False otherwise.

        Raises:
            ValueError: If the feature name is not a string.
        """

        if not isinstance(key, str):
            raise ValueError("Feature names should be strings.")

        ns = key.split(".")
        try:
            idx = self.names.index(ns[0])
            if len(ns) > 1:
                return self._features[idx][".".join(ns[1:])]
            return True
        except ValueError:
            return False

    def __getattr__(self, key):
        """
        Support accessing feature values using the dot notation.

        Args:
            key (str): The name of the feature to access.

        Returns:
            any: The value of the feature.

        Raises:
            AttributeError: If the feature is not found.
        """

        try:
            return self.__getattribute__(key)
        except AttributeError:
            try:
                names = [c._name for c in self.__dict__["_features"]]
                idx = names.index(key)
            except (ValueError, KeyError) as exc:
                raise AttributeError(key) from exc

            if isinstance(self._features[idx], FeatureVector):
                return self._features[idx]
            return self._features[idx]._value

    def __setattr__(self, key, value):
        """
        Support setting feature values using the dot notation.

        Args:
            key (str): The name of the feature to set.
            value (any): The value to set for the feature.

        Raises:
            AttributeError: If the feature is not found.
        """

        if key in ["_value", "_features", "_name"]:
            self.__dict__[key] = value
        else:
            try:
                idx = self.names.index(key)
            except ValueError as exc:
                raise AttributeError(key) from exc
            self._features[idx].set(value)

    def __getitem__(self, key):
        """
        Support accessing feature values using the bracket notation. This also supports accessing feature values by their index.

        Args:
            key (int or str): The index or name of the feature to access.

        Returns:
            any: The value of the feature.

        Raises:
            AssertionError: If the index is out of bounds.
            FeatureNotFoundError: If the feature is not found.
            KeyError: If the key is not an int or str.
        """

        if isinstance(key, int):
            if not (0 <= key < len(self._features)):
                raise IndexError(f"Feature index {key} out of bounds (0-{len(self._features)-1})")
            if isinstance(self._features[key], FeatureVector):
                return self._features[key]
            return self._features[key]._value

        if isinstance(key, str):
            ns = key.split(".")
            try:
                idx = self.names.index(ns[0])
            except ValueError as exc:
                raise FeatureNotFoundError(ns[0]) from exc
            if len(ns) > 1:
                return self._features[idx].__getitem__(".".join(ns[1:]))
            if isinstance(self._features[idx], FeatureVector):
                return self._features[idx]
            return self._features[idx]._value
        
        raise KeyError(key)

    def __setitem__(self, key, value):
        """
        Support setting feature values using the bracket notation. This also supports setting feature values by their index.

        Args:
            key (int or str): The index or name of the feature to set.
            value (any): The value to set for the feature.

        Raises:
            AssertionError: If the index is out of bounds.
            FeatureNotFoundError: If the feature is not found.
            KeyError: If the key is not an int or str.
        """

        if isinstance(key, int):
            assert 0 <= key <= len(self._features)
            self._features[key].set(value)
        elif isinstance(key, str):
            ns = key.split(".")
            try:
                idx = self.names.index(ns[0])
            except ValueError as exc:
                raise FeatureNotFoundError(ns[0]) from exc
            if len(ns) > 1:
                self._features[idx].__setitem__(".".join(ns[1:]), value)
            else:
                self._features[idx].set(value)
        else:
            raise KeyError(key)

    def set(self, value):
        """
        Set the values for each feature in the feature vector.

        Args:
            value (iterable): The values to set for the features.

        Returns:
            self: The updated FeatureVector object.

        Raises:
            ValueError: If the values are not iterable or if the number of values does not match the number of features.
        """
        try:
            iter(value)
        except TypeError as exc:
            raise ValueError("Values to be set must be iterable.") from exc

        if len(value) != len(self._features):
            raise ValueError(f"Cannot set {len(self._features)} features with {len(value)} values.")

        for v, f in zip(value, self._features):
            f.set(v)

        return self

    def get(self):
        """Get features in list format."""
        return self.to_list()

    def set_packed(self, values):
        """
        Set the packed values for the feature vector.

        Args:
            values (iterable): The packed values to set.
        """
        self.unpack(values)

    def to_dict(self):
        """Return a dictionary with the feature vector values."""

        r = {}
        for f in self._features:
            if isinstance(f, FeatureVector):
                r[f._name] = f.to_dict()  # pylint: disable=protected-access
            else:
                r[f._name] = f._value  # pylint: disable=protected-access
        return r

    def to_list(self):
        """Return a list with the feature vector values."""

        r = []
        for f in self._features:
            if isinstance(f, FeatureVector):
                r.append(f.to_list())
            else:
                r.append(f._value)  # pylint: disable=protected-access
        return r

    def __or__(self, other):
        """
        Merge the feature vector with another feature vector to obtain a new feature vector.

        Args:
            other (FeatureVector): The other feature vector to merge with.

        Returns:
            FeatureVector: A new feature vector that combines both feature vectors.
        """

        d = {}
        for f in self:
            d[f._name] = copy.deepcopy(f)
        for f in other:
            d[f._name] = copy.deepcopy(f)

        features = list(d.values())
        
        return FeatureVector(name=self._name, features=features)

    def pack(self):
        """
        Pack the feature vector into a single flattened array of values, with each value from the original ones normalized to [-1, 1].

        Returns:
            np.ndarray: A flattened array of packed values.
        """
        r = np.zeros(self.dimension)
        i = 0
        for f in self._features:
            n = f.pack()
            r[i:i + f.dimension] = n
            i += f.dimension
        return r

    def unpack(self, value):
        """
        Unpack the feature vector into a single flattened array of values, with each value from the normalized one [-1, 1] to the original ones.

        Args:
            value (iterable): The flattened array of packed values.

        Returns:
            self: The updated FeatureVector object.
        """
        i = 0
        for f in self._features:
            if f.dimension == 1:
                v = value[i]
            else:
                v = value[i:i + f.dimension]
            f.unpack(v)
            i += f.dimension
        return self

    def flatten_to_list(self):
        """Return a flattened list of all Feature objects, including nested ones."""
        features = []
        self._flatten_helper(self, features)
        return features

    @staticmethod
    def _flatten_helper(fv, features):
        """Helper function to flatten the features of a FeatureVector."""
        for f in fv.features:
            if isinstance(f, FeatureVector):
                FeatureVector._flatten_helper(f, features)
            else:
                features.append(f)


# Packed values within this distance outside [-1, 1] are round-off errors.
_PACK_TOLERANCE = 1e-9


def _snap_to_unit_interval(x):
    """Moves packed values that are outside [-1, 1] only by floating point
    round-off (e.g. 1 + 2e-16 after packing an unpacked 1) back to -1 or 1.
    Values farther outside are left as they are."""
    x = np.asarray(x, dtype=float)
    x = np.where((x > 1) & (x <= 1 + _PACK_TOLERANCE), 1.0, x)
    return np.where((x < -1) & (x >= -1 - _PACK_TOLERANCE), -1.0, x)


class RealVector(Feature):
    """A feature that is a vector of real numbers."""

    def __init__(self, dimension, min_value=None, max_value=None, name="", clip=False):  # pylint: disable=too-many-positional-arguments,too-many-arguments
        """
        Initialize the RealVector feature.

        Args:
            dimension (int): The dimension of the real vector.
            min_value (float, optional): The minimum value for the elements of the vector. Default is None.
            max_value (float, optional): The maximum value for the elements of the vector. Default is None.
            name (str, optional): The name of the feature. Default is an empty string.
            clip (bool, optional): Whether to clip the values to the range [min_value, max_value]. Default is False.

        Raises:
            AssertionError: If dimension is not an integer.
            ValueError: If the minimum value exceeds the maximum value.
        """
        super().__init__(name)

        assert isinstance(dimension, int), "Dimension must be an integer"

        self._dimension = dimension
        self._min_value = min_value
        self._max_value = max_value
        self._has_range = self._min_value is not None and self._max_value is not None
        self._clip = clip
        if self._has_range and self._min_value > self._max_value:
            raise ValueError(
                f"The minimum value {self._min_value} cannot exceed the maximum value {self._max_value}.")

    def __str__(self):
        """Return a string representation of the real vector."""
        return f"RealVector('{self._name}', {self.__dimension}, [{self._min_value}, {self._max_value}])"

    @property
    def dimension(self):
        """Return the dimension of the real vector."""
        return self._dimension

    @property
    def range(self):
        """Return the range of the real vector."""
        if self._has_range:
            return [self._min_value, self._max_value]
        return None

    def pack(self):
        """
        Pack the real vector into a flattened array of values in the interval [-1, 1].

        Returns:
            np.ndarray: A flattened array of packed values.

        Raises:
            ValueError: If value range information is not set or no value is set.
        """

        if not self._has_range:
            raise ValueError("Cannot pack without value range information.")

        if self._value is None:
            raise ValueError("Cannot pack as no value has been set.")

        x = np.array(self._value)
        M = self._max_value
        m = self._min_value
        return _snap_to_unit_interval(2 * ((x - m) / (M - m)) - 1)

    def unpack(self, value):
        """
        Unpack a flattened array of values in the interval [-1, 1] into the real vector.

        Args:
            value (iterable): The array of packed values.

        Raises:
            ValueError: If value range information is not set.
        """
        if not self._has_range:
            raise ValueError("Cannot unpack without value range information.")

        if np.isscalar(value):
            value = [value]
        # Compute in float64: generators produce float32, whose round-off
        # (1e-7) loses precision and could pack an endpoint -1 or 1 back to
        # farther outside [-1, 1] than the pack tolerance.
        x = np.asarray(value, dtype=float)
        M = self._max_value
        m = self._min_value
        self._value = 0.5 * ((M - m) * x + M + m)

    def set(self, value):
        """Set the value of the real vector, by default, clip is false and it
        will make sure the values are in the range of the real vector.

        Args:
            value (iterable): The values to set for the real vector.

        Raises:
            ValueError: If values are not iterable or do not match the dimension of the vector.
        """

        try:
            iter(value)
        except TypeError as exc:
            raise ValueError("Values must be iterable.") from exc
        v = np.array(value)
        if len(v) != self.dimension:
            raise ValueError(f"Expected a value of dimension {self.dimension} got {len(v)}.")
        if self._has_range and self._clip:
            np.clip(v, self._min_value, self._max_value, out=v)

        self._value = v


class Signal(Feature):
    """A feature that represents a raw signal (real-valued function of time)
    that can have arbitrary many samples. A signal cannot be packed or
    unpacked."""

    # pylint: disable=too-many-positional-arguments,too-many-arguments
    def __init__(self, name="", min_value=None, max_value=None,
                 sampling_period=1, clip=False):
        """Initialize a Signal feature.

        Args:
            name (str, optional): Name of the signal. Defaults to empty.
            min_value (Union[int,float], optional): Minimum value of signal. Defaults to Non.
            max_value (Union[int,float], optional): Maximum value of signal. Defaults to None.
            sampling_period (Union[int,float], optional): How frequently to sample the signal. Defaults to 1.
            clip (bool, optional): Indicates if canonized values should be clipped to range. Defaults to False."""

        super().__init__(name)
        self._min_value = min_value
        self._max_value = max_value
        self._has_range = self._min_value is not None and self._max_value is not None
        self._clip = clip
        self._sampling_period = sampling_period

    def __str__(self):
        """Return a string representation of the signal."""

        return f"Signal('{self._name}', [{self._min_value}, {self._max_value}])"

    @property
    def dimension(self):
        """Return the dimension of the signal, which is 1 (single 2D-array of
        timestamps and values)."""

        return 1

    @property
    def range(self):
        """Return the range of the signal."""

        if self._has_range:
            return [self._min_value, self._max_value]
        return None

    def pack(self):
        """
        Pack the signal.

        Raises:
            Exception: A signal cannot be packed.
        """

        # We could in principle pack a signal (the only problem for unpacking
        # is the unspecified length), but we do not see a current use for this
        # feature, so we skip implementing it.
        raise NotImplementedError("A signal cannot be packed.")

    def unpack(self, value):
        """
        Unpack the signal.

        Raises:
            NotImplementedError: A signal cannot be unpacked.
        """

        raise NotImplementedError("A signal cannot be unpacked.")

    def set(self, value):
        """
        Set the value of the signal.

        Args:
            value (list or list of lists): The values to set. Can be a single list of values or a list of timestamps and values.

        Raises:
            ValueError: If the values do not match the expected format.
        """
        # Convert timestamps.
        if np.isscalar(value[0]):

            # A single list of numbers. We interpret it as the samples and
            # create timestamps automatically according to the sampling period.
            t = self._sampling_period * np.arange(len(value))
            v = np.array(value)
        else:
            t = np.array(value[0])
            v = np.array(value[1])

        # Convert values.
        # We truncate the samples to timestamp length.
        v = v[:len(t)]
        if self._has_range and self._clip:
            np.clip(v, self._min_value, self._max_value, out=v)

        self._value = np.empty(shape=(2, len(t)))
        self._value[0, :] = t
        self._value[1, :] = v

    def synthesize_signal(self):
        return self._value


# Tolerance for comparing times that should be equal but differ by floating
# point error, as a fraction of the sampling period.
_TIME_TOLERANCE = 1e-9


def _sample_count(total_duration: float, sampling_period: float) -> int:
    """Number of samples at 0, sampling_period, ... up to total_duration
    inclusive. A duration that is a multiple of the sampling period up to
    floating point error (e.g. 0.3 / 0.1 = 2.9999999999999996) keeps its last
    sample."""
    return int(np.floor(total_duration / sampling_period + _TIME_TOLERANCE)) + 1


class SignalRepresentation(RealVector):
    """Base class for signal representations that can be synthesized to signals."""

    # pylint: disable=too-many-positional-arguments,too-many-arguments
    def __init__(self, N_control_points=0, sampling_period=1, min_value=None,
                 max_value=None, name="",
                 clip=False):
        """
        Initialize the SignalRepresentation object.

        Args:
            N_control_points (int): Number of control points.
            min_value (float, optional): Minimum value the signal can take at any point. Defaults to None.
            max_value (float, optional): Maximum value the signal can take at any point. Defaults to None.
            name (str, optional): Name of the signal. Defaults to "".
            clip (bool, optional): Indicates if canonized values should be clipped to range. Defaults to False.
        """
        super().__init__(dimension=N_control_points, min_value=min_value, max_value=max_value, name=name, clip=clip)
        self._sampling_period = sampling_period
        self._N_control_points = N_control_points

    def __str__(self):
        return f"SignalRepresentation('{self._name}', {self.__dimension}, [{self._min_value}, {self._max_value}])"

    def synthesize_signal(self):
        """
        Synthesize the signal from the control points.

        Raises:
            NotImplementedError: This method should be implemented by subclasses.
        """
        raise NotImplementedError()


class PiecewiseConstantSignal(SignalRepresentation):
    """Represents a piecewise constant signal."""

    # We assume that the signal begins from time 0.

    def __init__(self, piece_durations, sampling_period=1, min_value=None, max_value=None,  # pylint: disable=too-many-positional-arguments,too-many-arguments
                 name="", clip=False, round_duration=True):
        """
        Initialize the PiecewiseConstantSignal object.

        Args:
            piece_durations (list[int]): A list of how long each piece of the signal is.
            sampling_period (float): Duration between time samples.
            min_value (float, optional): Minimum value the signal can take at any point. Defaults to None.
            max_value (float, optional): Maximum value the signal can take at any point. Defaults to None.
            name (str, optional): Name of the signal. Defaults to "".
            clip (bool, optional): Indicates if control points should be clipped to range. Defaults to False.
            round_duration (bool, optional): Indicates if the summed durations should be rounded to the nearest integer. Defaults to True.
        """
        super().__init__(N_control_points=len(piece_durations), sampling_period=sampling_period, min_value=min_value,
                         max_value=max_value, name=name, clip=clip)
        self._piece_durations = piece_durations
        self._round_duration = round_duration

    def __str__(self):
        """Return a string representation of the piecewise constant signal."""

        duration = sum(self._piece_durations)
        if self._round_duration:
            duration = round(duration, 0)
        return (f"PiecewiseConstantSignal('{self._name}', "
                f"[{self._min_value}, {self._max_value}], "
                f"control_points={self._N_control_points}, duration={duration}, "
                f"piece_durations={self._piece_durations}, "
                f"sampling_period={self._sampling_period})")

    def synthesize_signal(self):
        """
        Synthesize a piecewise constant signal (timestamps and values) from the control points.

        Returns:
            list: A list containing two numpy arrays:
                - Timestamps: Array of timestamps corresponding to the start of each piece.
                - Values: Array of values for each piece in the signal.

        Raises:
            ValueError: If the number of control points does not match the expected number.
        """

        control_points = self._value

        if len(control_points) != self._N_control_points:
            raise ValueError(
                f"Expected {self._N_control_points} control points instead of {len(control_points)}.")

        total_duration = sum(self._piece_durations)
        # We round to the nearest integer to avoid problems when the piece
        # lengths do not exactly sum to an integer.
        if self._round_duration:
            total_duration = round(total_duration, 0)
        N_samples = _sample_count(total_duration, self._sampling_period)

        # Timestamps.
        timestamps = self._sampling_period * np.arange(N_samples)

        # Values. Piece i covers [start_i, end_i): a sample exactly at a
        # boundary belongs to the next piece, and times past the last piece
        # (the duration may be rounded up) take the last value, as does the
        # final sample. The piece is looked up from the boundaries instead of
        # accumulating durations, which put boundaries one sample late through
        # floating point error and advanced at most one piece per sample.
        piece_ends = np.cumsum(self._piece_durations)
        tolerance = _TIME_TOLERANCE * self._sampling_period
        pieces = np.searchsorted(piece_ends, timestamps + tolerance, side="right")
        pieces = np.minimum(pieces, len(control_points) - 1)
        pieces[-1] = len(control_points) - 1
        values = np.asarray(control_points, dtype=float)[pieces]

        return [timestamps, values]


class PerPointRanges:
    """Mixin that gives a RealVector (or a SignalRepresentation) a separate
    range for each of its components instead of one range shared by all.

    Put it before the vector class in the bases, e.g. ``class
    MySignal(PerPointRanges, SignalRepresentation)``, and call
    ``self._set_per_point_ranges(min_value, max_value)`` in ``__init__``
    after the vector class has been initialized.

    Every component is packed to [-1, 1] relative to its own range, so every
    test generator (random, OGAN, WOGAN, BO, ...) only produces values within
    the per-point ranges without any rejection of invalid tests. A component
    whose minimum equals its maximum is fixed: it packs to 0 and always
    unpacks to its fixed value (the generators still see it as a search
    dimension, but it has no effect).

    The usual scalar range (``range``, ``_min_value``, ``_max_value``) is kept
    as the envelope of the per-point ranges: the smallest minimum and the
    largest maximum. Code that needs one range for the whole signal, such as
    robustness scaling in STL monitors or plotting, uses the envelope."""

    @staticmethod
    def _broadcast_bound(bound, dimension, what):
        if bound is None:
            raise ValueError(f"Per-point ranges need a {what} value.")
        b = np.asarray(bound, dtype=float)
        if b.ndim == 0:
            return np.full(dimension, float(b))
        if b.shape != (dimension,):
            raise ValueError(f"Expected a scalar or {dimension} {what} values, got {len(b.reshape(-1))}.")
        return b.copy()

    def _set_per_point_ranges(self, min_value, max_value):
        mins = self._broadcast_bound(min_value, self.dimension, "minimum")
        maxs = self._broadcast_bound(max_value, self.dimension, "maximum")
        bad = np.nonzero(mins > maxs)[0]
        if len(bad) > 0:
            i = int(bad[0])
            raise ValueError(f"The minimum value {mins[i]} of point {i} cannot exceed its maximum value {maxs[i]}.")
        self._min_values = mins
        self._max_values = maxs
        # The envelope serves code that expects a single range.
        self._min_value = float(mins.min()) if len(mins) > 0 else None
        self._max_value = float(maxs.max()) if len(maxs) > 0 else None
        self._has_range = len(mins) > 0

    @property
    def min_values(self) -> np.ndarray:
        """The minimum value of each point."""
        return self._min_values.copy()

    @property
    def max_values(self) -> np.ndarray:
        """The maximum value of each point."""
        return self._max_values.copy()

    @property
    def point_ranges(self) -> list:
        """The range [min, max] of each point."""
        return [[float(m), float(M)] for m, M in zip(self._min_values, self._max_values)]

    def pack(self):
        if self._value is None:
            raise ValueError("Cannot pack as no value has been set.")

        x = np.asarray(self._value, dtype=float)
        m, M = self._min_values, self._max_values
        width = M - m
        # Fixed points (zero width) pack to the middle of [-1, 1].
        packed = np.zeros_like(x)
        np.divide(2 * (x - m), width, out=packed, where=width > 0)
        packed = np.where(width > 0, packed - 1, 0.0)
        return _snap_to_unit_interval(packed)

    def unpack(self, value):
        if np.isscalar(value):
            value = [value]
        x = np.asarray(value, dtype=float)
        m, M = self._min_values, self._max_values
        self._value = 0.5 * ((M - m) * x + M + m)

    def set(self, value):
        try:
            iter(value)
        except TypeError as exc:
            raise ValueError("Values must be iterable.") from exc
        v = np.array(value, dtype=float)
        if len(v) != self.dimension:
            raise ValueError(f"Expected a value of dimension {self.dimension} got {len(v)}.")
        if self._clip:
            v = np.clip(v, self._min_values, self._max_values)

        self._value = v


class BoundedPiecewiseConstantSignal(PerPointRanges, PiecewiseConstantSignal):
    """A piecewise constant signal with a separate range for each piece.

    ``min_value`` and ``max_value`` are each either a scalar, which applies to
    every piece, or a sequence with one value per piece. With scalars this
    behaves exactly like PiecewiseConstantSignal. Use it to restrict the shape
    of an input signal, for example to search only signals that are high in
    one piece and low in the next:

        BoundedPiecewiseConstantSignal(piece_durations=[10] * 4,
                                       min_value=[0, 60, 0, 0],
                                       max_value=[100, 100, 10, 100])

    A piece whose minimum equals its maximum is fixed to that value."""

    def __init__(self, piece_durations, sampling_period=1, min_value=None, max_value=None,  # pylint: disable=too-many-positional-arguments,too-many-arguments
                 name="", clip=False, round_duration=True):
        """
        Initialize the BoundedPiecewiseConstantSignal object.

        Args:
            piece_durations (list[float]): How long each piece of the signal is.
            sampling_period (float): Duration between time samples.
            min_value (float | list[float]): Minimum value of all pieces or of each piece.
            max_value (float | list[float]): Maximum value of all pieces or of each piece.
            name (str, optional): Name of the signal. Defaults to "".
            clip (bool, optional): Indicates if set values are clipped to the range of their piece. Defaults to False.
            round_duration (bool, optional): Indicates if the summed durations should be rounded to the nearest integer. Defaults to True.

        Raises:
            ValueError: If a bound is missing, has the wrong length, or a
                minimum exceeds its maximum.
        """
        # The parent gets no range: the per-point ranges set it below.
        super().__init__(piece_durations, sampling_period=sampling_period, name=name, clip=clip,
                         round_duration=round_duration)
        self._set_per_point_ranges(min_value, max_value)

    def __str__(self):
        duration = sum(self._piece_durations)
        if self._round_duration:
            duration = round(duration, 0)
        return (f"BoundedPiecewiseConstantSignal('{self._name}', "
                f"min_values={self._min_values.tolist()}, max_values={self._max_values.tolist()}, "
                f"control_points={self._N_control_points}, duration={duration}, "
                f"piece_durations={self._piece_durations}, "
                f"sampling_period={self._sampling_period})")


class PiecewiseLinearSignal(SignalRepresentation):
    """Represents a continuous function made up of linear pieces."""

    # We assume that the signal begins from time 0.

    def __init__(self, piece_durations, sampling_period=1, min_value=None, max_value=None,  # pylint: disable=too-many-positional-arguments,too-many-arguments
                 name="", clip=False, round_duration=True):
        super().__init__(N_control_points=len(piece_durations) + 1, sampling_period=sampling_period,
                         min_value=min_value, max_value=max_value, name=name, clip=clip)
        self._piece_durations = piece_durations
        self._round_duration = round_duration

    def __str__(self):
        duration = sum(self._piece_durations)
        if self._round_duration:
            duration = round(duration, 0)
        return (f"PiecewiseLinearSignal('{self._name}', "
                f"[{self._min_value}, {self._max_value}], "
                f"control_points={self._N_control_points}, duration={duration}, "
                f"piece_durations={self._piece_durations}, "
                f"sampling_period={self._sampling_period})")

    def synthesize_signal(self):
        control_points = self._value

        if len(control_points) != self._N_control_points:
            raise ValueError(
                f"Expected {self._N_control_points} control points instead of {len(control_points)}.")

        total_duration = sum(self._piece_durations)
        # We round to the nearest integer to avoid problems when the piece
        # lengths do not exactly sum to an integer.
        if self._round_duration:
            total_duration = round(total_duration, 0)
        N_samples = _sample_count(total_duration, self._sampling_period)

        # Timestamps.
        timestamps = self._sampling_period * np.arange(N_samples)

        # Values: linear interpolation between the control points, placed at
        # the piece boundaries. After the last piece (the duration may be
        # rounded up) the last control point is held. (This used to step
        # through the pieces with accumulated float offsets and could index
        # past the last control point, e.g. for pieces [5.3, 5.3].)
        knots = np.concatenate(([0.0], np.cumsum(self._piece_durations)))
        values = np.interp(timestamps, knots, np.asarray(control_points, dtype=float))

        return [timestamps, values]


class Real(Feature):
    """A real number (float)."""

    def __init__(self, name="", min_value=None, max_value=None, clip=False):
        """Initialize the Real object.

        Args:
            name (str, optional): Name of the real. Defaults to empty string.
            min_value (float, optional): Minimum value this real can be. Defaults to None.
            max_value (float, optional): Maximum value this real can be. Defaults to None.
            clip (bool, optional): Whether the set value should be clipped into the range, or raise a ValueError. Defaults to False.

        Raises:
            ValueError: If min_value is greater than max_value.
        """
        super().__init__(name)
        self._min_value = min_value
        self._max_value = max_value
        self._has_range = self._min_value is not None and self._max_value is not None
        self._clip = clip
        if self._has_range and self._min_value > self._max_value:
            raise ValueError(
                f"The minimum value {self._min_value} cannot exceed the maximum value {self._max_value}.")

    @property
    def range(self):
        """Return the range of the real value."""

        if self._has_range:
            return [self._min_value, self._max_value]
        return None

    def __str__(self):
        """Return a string representation of the real value."""

        return f"Real('{self._name}', [{self._min_value}, {self._max_value}])"

    def pack(self):
        """
        Pack the real value into the interval [-1, 1].

        Returns:
            float: The packed value.

        Raises:
            ValueError: If value range information is not set or no value is set.
        """

        if not self._has_range:
            raise ValueError("Cannot pack without value range information.")

        if self._value is None:
            raise ValueError("Cannot pack as no value has been set.")

        M = self._max_value
        m = self._min_value
        return float(_snap_to_unit_interval(2 * ((self._value - m) / (M - m)) - 1))

    def unpack(self, value):
        """
        Unpack a value from the interval [-1, 1] to the real value range.

        Args:
            value (float): The value to unpack.

        Raises:
            ValueError: If value range information is not set.
        """

        if not self._has_range:
            raise ValueError("Cannot unpack without value range information.")

        M = self._max_value
        m = self._min_value
        # Compute in float64, see RealVector.unpack.
        self._value = 0.5 * ((M - m) * float(value) + M + m)

    def set(self, value):
        """Set the value of the real number."""

        value = float(value)
        if self._has_range and self._clip:
            value = min(self._max_value, max(self._min_value, value))
        if self._has_range and value < self._min_value:
            raise ValueError(
                f"Cannot set a value '{value}' that is smaller than the minimum value '{self._min_value}'.")
        if self._has_range and value > self._max_value:
            raise ValueError(
                f"Cannot set a value '{value}' that is larger than the maximum value '{self._max_value}'.")

        self._value = value


def find_min_sampling_period(fv):
    """Finds the minimum sampling period of the features of the given feature
    vector if it exists. Otherwise return None."""

    m = None
    for feature in fv.flatten_to_list():
        if isinstance(feature, SignalRepresentation):
            if m is None:
                m = feature._sampling_period  # pylint: disable=protected-access
            else:
                m = min(m, feature._sampling_period)  # pylint: disable=protected-access

    return m
