using System;

namespace NN.Eva
{
    /// <summary>
    /// Shape and contiguous <see cref="float"/> data: the last dimension changes the fastest (row-major order).
    /// <see cref="Reshape(Shape)"/> and <see cref="Slice"/> make views: tensors with their own shape over the same data,
    /// without copying. A change of the data through a view is seen by the tensor and by its other views.
    /// A view is a small object, so it is created once, outside of the loop of training, and is reused: for example,
    /// the views of an incomplete last batch are made together with the pass. <see cref="Data"/>, the indexers,
    /// <see cref="Fill"/>, <see cref="Clear"/> and <see cref="CopyTo"/> allocate no memory.
    /// A tensor is not thread-safe: threads may read it together, but not write it while others read or write
    /// </summary>
    public sealed class Tensor
    {
        private readonly float[] _data;

        /// <summary>
        /// Position of the first element of the tensor in <see cref="_data"/>: a slice starts inside the data of another tensor
        /// </summary>
        private readonly int _offset;

        /// <summary>
        /// Tensor of zeros
        /// </summary>
        /// <exception cref="ArgumentNullException"><paramref name="shape"/> is null</exception>
        /// <exception cref="OutOfMemoryException">The shape has more elements than an array of the runtime may have
        /// (see <see cref="NN.Eva.Shape.Shape(int[])"/>), or there is not enough memory</exception>
        public Tensor(Shape shape)
        {
            Shape = shape ?? throw new ArgumentNullException(nameof(shape));
            _data = new float[shape.ElementCount];
        }

        /// <summary>
        /// Tensor with a copy of the values
        /// </summary>
        /// <param name="shape">Shape of the tensor</param>
        /// <param name="values">Values in row-major order, as many as the shape has elements</param>
        /// <exception cref="ArgumentNullException"><paramref name="shape"/> is null</exception>
        /// <exception cref="ArgumentException">The number of values is not the number of elements of the shape</exception>
        public Tensor(Shape shape, ReadOnlySpan<float> values)
            : this(shape)
        {
            if (values.Length != shape.ElementCount)
            {
                throw new ArgumentException($"{values.Length} values for the shape {shape} of {shape.ElementCount} elements.", nameof(values));
            }

            values.CopyTo(_data);
        }

        /// <summary>
        /// View: the data are not copied
        /// </summary>
        private Tensor(Shape shape, float[] data, int offset)
        {
            Shape = shape;
            _data = data;
            _offset = offset;
        }

        /// <summary>
        /// Shape of the tensor
        /// </summary>
        public Shape Shape { get; }

        /// <summary>
        /// Number of elements: <see cref="Shape.ElementCount"/>
        /// </summary>
        public int ElementCount => Shape.ElementCount;

        /// <summary>
        /// The data of the tensor in row-major order. The span is a window into the storage of the tensor, not a copy:
        /// writing into it changes the tensor and its views
        /// </summary>
        public Span<float> Data => new Span<float>(_data, _offset, Shape.ElementCount);

        /// <summary>
        /// Element of a tensor of rank 1
        /// </summary>
        /// <exception cref="ArgumentException">The rank is not 1</exception>
        /// <exception cref="ArgumentOutOfRangeException">The index is outside the dimension</exception>
        public float this[int i0]
        {
            get => _data[_offset + Shape.GetOffset(i0)];
            set => _data[_offset + Shape.GetOffset(i0)] = value;
        }

        /// <summary>
        /// Element of a tensor of rank 2
        /// </summary>
        /// <exception cref="ArgumentException">The rank is not 2</exception>
        /// <exception cref="ArgumentOutOfRangeException">An index is outside its dimension</exception>
        public float this[int i0, int i1]
        {
            get => _data[_offset + Shape.GetOffset(i0, i1)];
            set => _data[_offset + Shape.GetOffset(i0, i1)] = value;
        }

        /// <summary>
        /// Element of a tensor of rank 3
        /// </summary>
        /// <exception cref="ArgumentException">The rank is not 3</exception>
        /// <exception cref="ArgumentOutOfRangeException">An index is outside its dimension</exception>
        public float this[int i0, int i1, int i2]
        {
            get => _data[_offset + Shape.GetOffset(i0, i1, i2)];
            set => _data[_offset + Shape.GetOffset(i0, i1, i2)] = value;
        }

        /// <summary>
        /// Element of a tensor of rank 4
        /// </summary>
        /// <exception cref="ArgumentException">The rank is not 4</exception>
        /// <exception cref="ArgumentOutOfRangeException">An index is outside its dimension</exception>
        public float this[int i0, int i1, int i2, int i3]
        {
            get => _data[_offset + Shape.GetOffset(i0, i1, i2, i3)];
            set => _data[_offset + Shape.GetOffset(i0, i1, i2, i3)] = value;
        }

        /// <summary>
        /// View with another shape of the same number of elements, for example <c>[batch, context, embedding]</c> →
        /// <c>[batch, context · embedding]</c>. The order of the elements does not change.
        /// Allocates the view: create it once, not on every step of training
        /// </summary>
        /// <exception cref="ArgumentNullException"><paramref name="shape"/> is null</exception>
        /// <exception cref="ArgumentException">The number of elements of the shape is different</exception>
        public Tensor Reshape(Shape shape)
        {
            if (shape == null)
            {
                throw new ArgumentNullException(nameof(shape));
            }

            if (shape.ElementCount != ElementCount)
            {
                throw new ArgumentException($"A tensor of the shape {Shape} ({ElementCount} elements) can't be reshaped to {shape} ({shape.ElementCount} elements).",
                                            nameof(shape));
            }

            return new Tensor(shape, _data, _offset);
        }

        /// <summary>
        /// View with another shape of the same number of elements: <c>tensor.Reshape(32, 784)</c>.
        /// Allocates the view and the shape: create it once, not on every step of training
        /// </summary>
        /// <exception cref="ArgumentException">The shape is wrong or has another number of elements</exception>
        public Tensor Reshape(params int[] dimensions)
        {
            return Reshape(new Shape(dimensions));
        }

        /// <summary>
        /// View of a part of the first dimension: the examples from <paramref name="start"/> to
        /// <paramref name="start"/> + <paramref name="length"/> - 1 of a batch. The other dimensions are the same.
        /// Allocates the view (and its shape, if the part is smaller than the first dimension): create it once,
        /// not on every step of training. To copy one example without a view, use
        /// <c>Data.Slice(index * Shape.GetStride(0), Shape.GetStride(0))</c>
        /// </summary>
        /// <param name="start">First index of the first dimension</param>
        /// <param name="length">Number of indices, at least 1</param>
        /// <exception cref="InvalidOperationException">The tensor has rank 0: it has no first dimension</exception>
        /// <exception cref="ArgumentOutOfRangeException">The part is empty or is outside the first dimension</exception>
        public Tensor Slice(int start, int length)
        {
            if (Shape.Rank == 0)
            {
                throw new InvalidOperationException("A tensor of rank 0 has no first dimension to slice.");
            }

            int size = Shape[0];

            if (start < 0 || start >= size)
            {
                throw new ArgumentOutOfRangeException(nameof(start), start, $"The first dimension of the shape {Shape} has no index {start}.");
            }

            if (length <= 0 || length > size - start)
            {
                throw new ArgumentOutOfRangeException(nameof(length), length,
                                                      $"A slice of {length} from index {start} of the first dimension of the shape {Shape}: from 1 to {size - start} is expected.");
            }

            Shape shape = length == size ? Shape : Shape.WithDimension(0, length);

            return new Tensor(shape, _data, _offset + start * Shape.GetStride(0));
        }

        /// <summary>
        /// Sets all elements to a value
        /// </summary>
        public void Fill(float value)
        {
            Data.Fill(value);
        }

        /// <summary>
        /// Sets all elements to zero
        /// </summary>
        public void Clear()
        {
            Data.Clear();
        }

        /// <summary>
        /// Copies the data into a tensor of the same shape
        /// </summary>
        /// <exception cref="ArgumentNullException"><paramref name="destination"/> is null</exception>
        /// <exception cref="ArgumentException">The shapes are different</exception>
        public void CopyTo(Tensor destination)
        {
            if (destination == null)
            {
                throw new ArgumentNullException(nameof(destination));
            }

            if (destination.Shape != Shape)
            {
                throw new ArgumentException($"A tensor of the shape {Shape} can't be copied into a tensor of the shape {destination.Shape}.",
                                            nameof(destination));
            }

            Data.CopyTo(destination.Data);
        }

        /// <summary>
        /// Copy of the data in row-major order
        /// </summary>
        public float[] ToArray()
        {
            return Data.ToArray();
        }

        /// <summary>
        /// The shape, for example <c>Tensor [32, 784]</c>; the data are not printed
        /// </summary>
        public override string ToString()
        {
            return "Tensor " + Shape;
        }
    }
}
