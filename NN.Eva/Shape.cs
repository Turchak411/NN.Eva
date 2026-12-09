using System;
using System.Text;

namespace NN.Eva
{
    /// <summary>
    /// Immutable shape of a tensor: the sizes of its dimensions, the first one is usually the batch.
    /// The data of a tensor are contiguous, the last dimension changes the fastest (row-major order):
    /// sequences are <c>[batch, time, features]</c>, images are <c>[batch, channels, height, width]</c>
    /// </summary>
    /// <remarks>
    /// A shape of rank 0, <see cref="Scalar"/>, has one element: the shape of one example that is a number, for example
    /// the class index of <see cref="Losses.Loss.CrossEntropy()"/> or a class label at the input of a model. A batch of
    /// such examples is a tensor <c>[batch]</c>
    /// </remarks>
    public sealed class Shape : IEquatable<Shape>
    {
        private readonly int[] _dimensions;

        /// <summary>
        /// Distance in elements between neighbouring indices of every dimension: the product of the following dimensions
        /// </summary>
        private readonly int[] _strides;

        /// <summary>
        /// Shape with the given sizes of the dimensions, for example <c>new Shape(32, 784)</c>.
        /// A shape may have up to <see cref="int.MaxValue"/> elements, but a <see cref="Tensor"/> of it needs an array
        /// of that length, and the runtime limits arrays lower: on .NET to a little less than <see cref="int.MaxValue"/>
        /// elements, on .NET Framework the size of an object is limited to 2 GB by default
        /// </summary>
        /// <param name="dimensions">Sizes of the dimensions; the array is copied. No dimensions give the shape of rank 0,
        /// as <see cref="Scalar"/></param>
        /// <exception cref="ArgumentNullException"><paramref name="dimensions"/> is null</exception>
        /// <exception cref="ArgumentException">A dimension is zero or negative,
        /// or the number of elements is greater than <see cref="int.MaxValue"/></exception>
        public Shape(params int[] dimensions)
        {
            if (dimensions == null)
            {
                throw new ArgumentNullException(nameof(dimensions));
            }

            _dimensions = (int[])dimensions.Clone();
            _strides = new int[_dimensions.Length];

            // All sizes are checked before the product: a zero dimension is reported as such, not as an overflow of the others
            for (int axis = 0; axis < _dimensions.Length; axis++)
            {
                if (_dimensions[axis] <= 0)
                {
                    throw new ArgumentException($"Dimension {axis} of the shape {Format(_dimensions)} is {_dimensions[axis]}, a positive size is expected.",
                                                nameof(dimensions));
                }
            }

            long elementCount = 1;

            for (int axis = _dimensions.Length - 1; axis >= 0; axis--)
            {
                // The stride of a dimension is the number of elements of the following ones: it fits into int,
                // because elementCount is checked on every step
                _strides[axis] = (int)elementCount;
                elementCount *= _dimensions[axis];

                if (elementCount > int.MaxValue)
                {
                    throw new ArgumentException($"The shape {Format(_dimensions)} has more than {int.MaxValue} elements.", nameof(dimensions));
                }
            }

            ElementCount = (int)elementCount;
        }

        /// <summary>
        /// The shape of rank 0, <c>[]</c>: one element, the shape of one example that is a number
        /// </summary>
        public static Shape Scalar { get; } = new Shape();

        /// <summary>
        /// Number of dimensions, 0 for <see cref="Scalar"/>
        /// </summary>
        public int Rank => _dimensions.Length;

        /// <summary>
        /// Number of elements: the product of all dimensions
        /// </summary>
        public int ElementCount { get; }

        /// <summary>
        /// Sizes of the dimensions
        /// </summary>
        public ReadOnlySpan<int> Dimensions => _dimensions;

        /// <summary>
        /// Size of a dimension
        /// </summary>
        /// <param name="axis">Number of the dimension, from 0 to <see cref="Rank"/> - 1</param>
        /// <exception cref="ArgumentOutOfRangeException">There is no such dimension</exception>
        public int this[int axis]
        {
            get
            {
                CheckAxis(axis);
                return _dimensions[axis];
            }
        }

        /// <summary>
        /// Distance in elements between neighbouring indices of a dimension: the product of the following dimensions.
        /// The stride of the last dimension is 1
        /// </summary>
        /// <param name="axis">Number of the dimension, from 0 to <see cref="Rank"/> - 1</param>
        /// <exception cref="ArgumentOutOfRangeException">There is no such dimension</exception>
        public int GetStride(int axis)
        {
            CheckAxis(axis);
            return _strides[axis];
        }

        /// <summary>
        /// The same shape with another size of one dimension, for example a smaller batch
        /// </summary>
        /// <param name="axis">Number of the dimension, from 0 to <see cref="Rank"/> - 1</param>
        /// <param name="size">New size of the dimension</param>
        /// <exception cref="ArgumentOutOfRangeException">There is no such dimension</exception>
        /// <exception cref="ArgumentException">The size is zero or negative, or the number of elements is too large</exception>
        public Shape WithDimension(int axis, int size)
        {
            CheckAxis(axis);

            if (size <= 0)
            {
                throw new ArgumentException($"Size {size} of dimension {axis} of the shape {this}: a positive size is expected.", nameof(size));
            }

            if ((long)(ElementCount / _dimensions[axis]) * size > int.MaxValue)
            {
                throw new ArgumentException($"Size {size} of dimension {axis} of the shape {this}: the shape would have more than {int.MaxValue} elements.",
                                            nameof(size));
            }

            int[] dimensions = (int[])_dimensions.Clone();
            dimensions[axis] = size;

            return new Shape(dimensions);
        }

        /// <summary>
        /// Position of an element in the contiguous data: Σ index[axis] · stride[axis]
        /// </summary>
        /// <param name="indices">Index of every dimension</param>
        /// <exception cref="ArgumentException">The number of indices is not <see cref="Rank"/></exception>
        /// <exception cref="ArgumentOutOfRangeException">An index is outside its dimension</exception>
        public int GetOffset(ReadOnlySpan<int> indices)
        {
            if (indices.Length != Rank)
            {
                throw new ArgumentException(WrongIndexCount(indices.Length), nameof(indices));
            }

            int offset = 0;

            for (int axis = 0; axis < indices.Length; axis++)
            {
                offset += CheckIndex(axis, indices[axis], nameof(indices)) * _strides[axis];
            }

            return offset;
        }

        /// <summary>
        /// Position of an element of a shape of rank 1
        /// </summary>
        /// <exception cref="ArgumentException">The rank is not 1</exception>
        /// <exception cref="ArgumentOutOfRangeException">The index is outside the dimension</exception>
        public int GetOffset(int i0)
        {
            CheckRank(1);
            return CheckIndex(0, i0, nameof(i0));
        }

        /// <summary>
        /// Position of an element of a shape of rank 2
        /// </summary>
        /// <exception cref="ArgumentException">The rank is not 2</exception>
        /// <exception cref="ArgumentOutOfRangeException">An index is outside its dimension</exception>
        public int GetOffset(int i0, int i1)
        {
            CheckRank(2);
            return CheckIndex(0, i0, nameof(i0)) * _strides[0] + CheckIndex(1, i1, nameof(i1));
        }

        /// <summary>
        /// Position of an element of a shape of rank 3
        /// </summary>
        /// <exception cref="ArgumentException">The rank is not 3</exception>
        /// <exception cref="ArgumentOutOfRangeException">An index is outside its dimension</exception>
        public int GetOffset(int i0, int i1, int i2)
        {
            CheckRank(3);
            return CheckIndex(0, i0, nameof(i0)) * _strides[0] + CheckIndex(1, i1, nameof(i1)) * _strides[1] + CheckIndex(2, i2, nameof(i2));
        }

        /// <summary>
        /// Position of an element of a shape of rank 4
        /// </summary>
        /// <exception cref="ArgumentException">The rank is not 4</exception>
        /// <exception cref="ArgumentOutOfRangeException">An index is outside its dimension</exception>
        public int GetOffset(int i0, int i1, int i2, int i3)
        {
            CheckRank(4);
            return CheckIndex(0, i0, nameof(i0)) * _strides[0] + CheckIndex(1, i1, nameof(i1)) * _strides[1] +
                   CheckIndex(2, i2, nameof(i2)) * _strides[2] + CheckIndex(3, i3, nameof(i3));
        }

        /// <summary>
        /// The same rank and the same sizes of all dimensions
        /// </summary>
        public bool Equals(Shape? other)
        {
            if (ReferenceEquals(this, other))
            {
                return true;
            }

            if (other is null || other._dimensions.Length != _dimensions.Length)
            {
                return false;
            }

            for (int axis = 0; axis < _dimensions.Length; axis++)
            {
                if (other._dimensions[axis] != _dimensions[axis])
                {
                    return false;
                }
            }

            return true;
        }

        /// <summary>
        /// A shape with the same rank and the same sizes of all dimensions
        /// </summary>
        public override bool Equals(object? obj)
        {
            return Equals(obj as Shape);
        }

        /// <summary>
        /// Hash of the dimensions: equal shapes have equal hashes
        /// </summary>
        public override int GetHashCode()
        {
            // HashCode is not available for netstandard2.0
            unchecked
            {
                int hash = 17;

                foreach (int dimension in _dimensions)
                {
                    hash = hash * 31 + dimension;
                }

                return hash;
            }
        }

        /// <summary>
        /// Both shapes are null, or they have the same rank and the same sizes of all dimensions
        /// </summary>
        public static bool operator ==(Shape? left, Shape? right)
        {
            return left is null ? right is null : left.Equals(right);
        }

        /// <summary>
        /// The shapes are not equal (see the operator ==)
        /// </summary>
        public static bool operator !=(Shape? left, Shape? right)
        {
            return !(left == right);
        }

        /// <summary>
        /// The dimensions in brackets, for example <c>[32, 784]</c>
        /// </summary>
        public override string ToString()
        {
            return Format(_dimensions);
        }

        /// <summary>
        /// The indices of the element at <paramref name="offset"/> in the data, for the messages of the library
        /// </summary>
        internal int[] GetIndices(int offset)
        {
            int[] indices = new int[_dimensions.Length];
            for (int axis = _dimensions.Length - 1; axis >= 0; axis--)
            {
                indices[axis] = offset % _dimensions[axis];
                offset /= _dimensions[axis];
            }

            return indices;
        }

        /// <summary>
        /// The indices of the element at <paramref name="offset"/> in brackets, for example <c>[1, 0]</c>
        /// </summary>
        internal string FormatIndices(int offset)
        {
            return Format(GetIndices(offset));
        }

        private static string Format(int[] dimensions)
        {
            var text = new StringBuilder("[");

            for (int axis = 0; axis < dimensions.Length; axis++)
            {
                if (axis > 0)
                {
                    text.Append(", ");
                }

                text.Append(dimensions[axis]);
            }

            return text.Append(']').ToString();
        }

        private void CheckAxis(int axis)
        {
            if ((uint)axis >= (uint)_dimensions.Length)
            {
                throw new ArgumentOutOfRangeException(nameof(axis), axis, $"The shape {this} has no dimension {axis}.");
            }
        }

        /// <summary>
        /// The overloads with separate indices (i0, i1, ...) take as many indices as the rank: there is no single wrong
        /// parameter to name, so the exception has no parameter name
        /// </summary>
        private void CheckRank(int indexCount)
        {
            if (_dimensions.Length != indexCount)
            {
                throw new ArgumentException(WrongIndexCount(indexCount));
            }
        }

        private string WrongIndexCount(int indexCount)
        {
            return $"The shape {this} of rank {Rank} needs {Rank} {(Rank == 1 ? "index" : "indices")}, {indexCount} given.";
        }

        /// <param name="axis">Dimension of the index</param>
        /// <param name="index">The index</param>
        /// <param name="parameterName">Parameter of the public method that has the index: i0, i1, ... or indices</param>
        private int CheckIndex(int axis, int index, string parameterName)
        {
            if ((uint)index >= (uint)_dimensions[axis])
            {
                throw new ArgumentOutOfRangeException(parameterName, index,
                                                      $"Index {index} is outside dimension {axis} of size {_dimensions[axis]} of the shape {this}.");
            }

            return index;
        }
    }
}
