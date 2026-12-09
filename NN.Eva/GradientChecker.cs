using System;
using System.Collections.Generic;
using NN.Eva.Layers;

namespace NN.Eva
{
    /// <summary>
    /// Compares the analytic gradients of a layer, by its inputs and by its parameters, with central differences:
    /// the test of the correctness of a backward pass
    /// </summary>
    /// <remarks>
    /// <para>
    /// The scalar is L = Σ y ⊙ G over the output y with a random G of the standard normal distribution; its sums are in
    /// double. So the gradient of L by the output is G, and the layer gets a gradient of a general form.
    /// The numeric gradient of an element x is (L(x + h) − L(x − h)) / (2h) with h = <see cref="Step"/>.
    /// </para>
    /// <para>
    /// The error of an element is |a − n| / max(|a|, |n|, <see cref="MinimumMagnitude"/>) for the analytic gradient a
    /// and the numeric one n: relative for the gradients of at least <see cref="MinimumMagnitude"/> and absolute for
    /// the smaller ones, whose differences are mostly the rounding of float.
    /// </para>
    /// <para>
    /// Besides the values, the check catches the wrong use of the buffers: the gradients by the inputs start as NaN,
    /// so a layer must overwrite them, and the gradients by the parameters start as 1, so a layer must add to them.
    /// The pass is in the mode <see cref="Mode"/>, and its generator of the random values is reset before each forward
    /// pass: a layer such as dropout gets the same mask each time.
    /// </para>
    /// <para>
    /// A check is deterministic for the same <see cref="Seed"/>. It is slow: two forward passes per checked element.
    /// It is meant for tests; it is not thread-safe.
    /// </para>
    /// </remarks>
    public sealed class GradientChecker
    {
        // Keys of the derived streams of the generator (RandomGenerator.DeriveSeed)
        private const long OutputGradientPurpose = 0x2E5F_8A41_B7C3_9D06;
        private const long SamplePurpose = 0x51D9_03C6_E82A_74BF;
        private const long PassPurpose = 0x7A16_C4E9_3F50_B28D;

        private float _step = 1e-2f;
        private double _tolerance = 1e-2;
        private double _minimumMagnitude = 1e-2;
        private int _maxElementsPerTensor = 100;
        private PassMode _mode = PassMode.Training;

        /// <summary>
        /// The step h of the central difference, 0.01 by default. A smaller step gives more rounding error of float,
        /// a larger one — more error of the curvature. The values of an input must be farther than the step from a kink,
        /// for example from zero for ReLU
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The value is not positive and finite</exception>
        public float Step
        {
            get => _step;
            set
            {
                if (!(value > 0) || float.IsInfinity(value))
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "The step must be positive and finite.");
                }

                _step = value;
            }
        }

        /// <summary>
        /// The largest allowed error of an element, 0.01 by default: the differences of float are noisy, so the tolerance
        /// is 10⁻³–10⁻² (docs/IMPROVEMENTS.md, 5.4)
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The value is not positive and finite</exception>
        public double Tolerance
        {
            get => _tolerance;
            set
            {
                if (!(value > 0) || double.IsInfinity(value))
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "The tolerance must be positive and finite.");
                }

                _tolerance = value;
            }
        }

        /// <summary>
        /// The smallest denominator of the relative error, 0.01 by default: below it the error is absolute.
        /// It protects from the division by zero and from the noise of the gradients near zero
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The value is not positive and finite</exception>
        public double MinimumMagnitude
        {
            get => _minimumMagnitude;
            set
            {
                if (!(value > 0) || double.IsInfinity(value))
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "The minimum magnitude must be positive and finite.");
                }

                _minimumMagnitude = value;
            }
        }

        /// <summary>
        /// The most checked elements of one tensor, 100 by default. A larger tensor is checked on a random sample
        /// of distinct elements
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The value is not positive</exception>
        public int MaxElementsPerTensor
        {
            get => _maxElementsPerTensor;
            set
            {
                if (value <= 0)
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "The number of elements must be positive.");
                }

                _maxElementsPerTensor = value;
            }
        }

        /// <summary>
        /// Mode of the pass, <see cref="PassMode.Training"/> by default
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The value is not a value of <see cref="PassMode"/></exception>
        public PassMode Mode
        {
            get => _mode;
            set
            {
                if (value != PassMode.Training && value != PassMode.Inference)
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "Unknown mode of a pass.");
                }

                _mode = value;
            }
        }

        /// <summary>
        /// Seed of G, of the sample of the elements and of the generator of the pass, 0 by default
        /// </summary>
        public long Seed { get; set; }

        /// <summary>
        /// Checks the gradients of <paramref name="layer"/> by all its inputs and by its trainable parameters
        /// (<see cref="Parameter.Trainable"/>), frozen ones included
        /// </summary>
        /// <remarks>
        /// The check calls <see cref="ILayer.Build"/> with the shapes of the inputs without the batch: a layer that is not
        /// built yet creates its parameters there, but nobody initializes them. So build and initialize the layer first:
        /// a check with parameters of zeros misses many errors. During the check the elements of the inputs and of the
        /// parameters are changed by the step; afterwards they have their values again. <see cref="Parameter.Gradient"/>
        /// does not change: the layer gets other buffers
        /// </remarks>
        /// <param name="layer">The layer, built and initialized</param>
        /// <param name="inputs">The inputs, with the batch as the first dimension</param>
        /// <returns>Whether the check passed, and the worst element</returns>
        /// <exception cref="ArgumentNullException"><paramref name="layer"/>, <paramref name="inputs"/> or an input is null</exception>
        /// <exception cref="ArgumentException">There are no inputs, an input has no batch dimension, or the batches differ</exception>
        public GradientCheckResult CheckLayer(ILayer layer, IReadOnlyList<Tensor> inputs)
        {
            if (layer == null)
            {
                throw new ArgumentNullException(nameof(layer));
            }

            Shape[] exampleShapes = GetExampleShapes(inputs, out int batchSize);
            Shape outputShape = WithBatch(batchSize, layer.Build(exampleShapes));
            var pass = new LayerPass(layer, inputs, exampleShapes, batchSize, outputShape, _mode, Seed);

            // The analytic gradients
            var inputGradients = new Tensor?[inputs.Count];
            for (int index = 0; index < inputs.Count; index++)
            {
                var gradient = new Tensor(inputs[index].Shape);
                gradient.Fill(float.NaN);   // the layer must overwrite them
                inputGradients[index] = gradient;
            }

            IReadOnlyList<Parameter> parameters = layer.Parameters;
            var parameterGradients = new Tensor?[parameters.Count];
            for (int index = 0; index < parameters.Count; index++)
            {
                if (parameters[index].Trainable)
                {
                    var gradient = new Tensor(parameters[index].Shape);
                    gradient.Fill(1);   // the layer must add to them
                    parameterGradients[index] = gradient;
                }
            }

            pass.Backward(inputGradients, parameterGradients);
            foreach (Tensor? gradient in parameterGradients)
            {
                if (gradient != null)
                {
                    Span<float> data = gradient.Data;
                    for (int index = 0; index < data.Length; index++)
                    {
                        data[index] -= 1;
                    }
                }
            }

            // The numeric gradients
            var worst = new Worst();
            var sampleRandom = new RandomGenerator(RandomGenerator.DeriveSeed(Seed, SamplePurpose));
            for (int index = 0; index < inputs.Count; index++)
            {
                CheckTensor(pass, inputs[index], inputGradients[index]!, "input " + index.ToString(System.Globalization.CultureInfo.InvariantCulture), sampleRandom, ref worst);
            }

            for (int index = 0; index < parameters.Count; index++)
            {
                Tensor? gradient = parameterGradients[index];
                if (gradient != null)
                {
                    CheckTensor(pass, parameters[index].Value, gradient, parameters[index].Name, sampleRandom, ref worst);
                }
            }

            // Every input has an element, so at least one element is checked
            return new GradientCheckResult(_tolerance, worst.Count, worst.Error, worst.Tensor!, worst.Index!, worst.Analytic, worst.Numeric);
        }

        private static Shape[] GetExampleShapes(IReadOnlyList<Tensor> inputs, out int batchSize)
        {
            if (inputs == null)
            {
                throw new ArgumentNullException(nameof(inputs));
            }

            if (inputs.Count == 0)
            {
                throw new ArgumentException("A layer has at least one input.", nameof(inputs));
            }

            batchSize = 0;
            var shapes = new Shape[inputs.Count];
            for (int index = 0; index < inputs.Count; index++)
            {
                Tensor input = inputs[index] ?? throw new ArgumentNullException(nameof(inputs), $"Input {index} is null.");
                Shape shape = input.Shape;
                if (shape.Rank < 2)
                {
                    throw new ArgumentException($"Input {index} {shape} must have the batch as the first dimension and at least one more.", nameof(inputs));
                }

                if (index == 0)
                {
                    batchSize = shape[0];
                }
                else if (shape[0] != batchSize)
                {
                    throw new ArgumentException($"Input {index} {shape} has a batch of {shape[0]}, input 0 — of {batchSize}.", nameof(inputs));
                }

                shapes[index] = new Shape(shape.Dimensions.Slice(1).ToArray());
            }

            return shapes;
        }

        private static Shape WithBatch(int batchSize, Shape exampleShape)
        {
            int[] dimensions = new int[exampleShape.Rank + 1];
            dimensions[0] = batchSize;
            exampleShape.Dimensions.CopyTo(dimensions.AsSpan(1));
            return new Shape(dimensions);
        }

        /// <summary>
        /// The indices of the checked elements, in order: all of them or a random sample
        /// </summary>
        private int[] Sample(int count, RandomGenerator random)
        {
            int[] indices = new int[count];
            for (int index = 0; index < count; index++)
            {
                indices[index] = index;
            }

            if (count <= _maxElementsPerTensor)
            {
                return indices;
            }

            // The first elements of a partial Fisher–Yates shuffle
            for (int index = 0; index < _maxElementsPerTensor; index++)
            {
                int other = random.NextInt(index, count);
                (indices[index], indices[other]) = (indices[other], indices[index]);
            }

            int[] sample = indices.AsSpan(0, _maxElementsPerTensor).ToArray();
            Array.Sort(sample);
            return sample;
        }

        private void CheckTensor(LayerPass pass, Tensor values, Tensor analytic, string name, RandomGenerator random, ref Worst worst)
        {
            foreach (int index in Sample(values.ElementCount, random))
            {
                float original = values.Data[index];
                float plus = original + _step;
                float minus = original - _step;

                values.Data[index] = plus;
                double lossPlus = pass.Loss();
                values.Data[index] = minus;
                double lossMinus = pass.Loss();
                values.Data[index] = original;

                // The real step: x ± h is rounded to float
                double numeric = (lossPlus - lossMinus) / ((double)plus - minus);
                double analyticValue = analytic.Data[index];
                double scale = Math.Max(Math.Max(Math.Abs(analyticValue), Math.Abs(numeric)), _minimumMagnitude);
                double error = Math.Abs(analyticValue - numeric) / scale;
                if (double.IsNaN(error) || double.IsInfinity(error))
                {
                    error = double.PositiveInfinity;
                }

                worst.Count++;
                if (worst.Count == 1 || error > worst.Error)
                {
                    worst.Error = error;
                    worst.Tensor = name;
                    worst.Index = GetIndices(values.Shape, index);
                    worst.Analytic = analyticValue;
                    worst.Numeric = numeric;
                }
            }
        }

        private static int[] GetIndices(Shape shape, int offset)
        {
            int[] indices = new int[shape.Rank];
            for (int axis = shape.Rank - 1; axis >= 0; axis--)
            {
                indices[axis] = offset % shape[axis];
                offset /= shape[axis];
            }

            return indices;
        }

        private struct Worst
        {
            public int Count;
            public double Error;
            public string? Tensor;
            public int[]? Index;
            public double Analytic;
            public double Numeric;
        }

        /// <summary>
        /// One pass of the layer with G: the forward pass gives L, the backward pass gives the analytic gradients
        /// </summary>
        private sealed class LayerPass
        {
            private readonly ILayer _layer;
            private readonly IReadOnlyList<Tensor> _inputs;
            private readonly LayerState? _state;
            private readonly PassContext _context;
            private readonly long _passSeed;
            private readonly Tensor _output;
            private readonly Tensor _outputGradient;

            public LayerPass(ILayer layer, IReadOnlyList<Tensor> inputs, Shape[] exampleShapes, int batchSize, Shape outputShape, PassMode mode, long seed)
            {
                _layer = layer;
                _inputs = inputs;
                _state = layer.CreateState(exampleShapes, batchSize);
                _passSeed = RandomGenerator.DeriveSeed(seed, PassPurpose);
                _context = new PassContext(mode, new RandomGenerator(_passSeed));
                _output = new Tensor(outputShape);
                _outputGradient = new Tensor(outputShape);
                new RandomGenerator(RandomGenerator.DeriveSeed(seed, OutputGradientPurpose)).FillNormal(_outputGradient.Data, 0, 1);
            }

            /// <summary>
            /// L = Σ y ⊙ G, summed in double
            /// </summary>
            public double Loss()
            {
                Forward();
                ReadOnlySpan<float> y = _output.Data;
                ReadOnlySpan<float> g = _outputGradient.Data;
                double sum = 0;
                for (int index = 0; index < y.Length; index++)
                {
                    sum += (double)y[index] * g[index];
                }

                return sum;
            }

            public void Backward(Tensor?[] inputGradients, Tensor?[] parameterGradients)
            {
                Forward();
                _layer.Backward(_inputs, _output, _outputGradient, inputGradients, parameterGradients, _state, _context);
            }

            private void Forward()
            {
                _context.Random.Reset(_passSeed);
                _layer.Forward(_inputs, _output, _state, _context);
            }
        }
    }
}
