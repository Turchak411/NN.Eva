using System;
using System.Collections.Generic;
using System.Globalization;
using NN.Eva.Layers;
using NN.Eva.Losses;

namespace NN.Eva
{
    /// <summary>
    /// Compares the analytic gradients of a layer, by its inputs and by its parameters, with central differences,
    /// and checks that the layer keeps the contract of <see cref="ILayer"/>: the test of the correctness of a backward pass.
    /// <see cref="CheckLoss"/> checks a loss function the same way
    /// </summary>
    /// <remarks>
    /// <para>
    /// The scalar is L = Σ y ⊙ G over the output y with a random G of the standard normal distribution; its sums are in
    /// double. So the gradient of L by the output is G, and the layer gets a gradient of a general form.
    /// The numeric gradient of an element x is (L(x₊) − L(x₋)) / (x₊ − x₋), where x± = x ± h rounded to float and
    /// h = <see cref="Step"/>.
    /// </para>
    /// <para>
    /// The error of a tensor is ‖a − n‖ / max(‖a‖, ‖n‖, <see cref="MinimumMagnitude"/>) over its checked elements, for
    /// the analytic gradients a and the numeric ones n. The norm averages the rounding noise of float over the elements,
    /// and the scale is the tensor's own: small gradients, for example of a mean over a large batch, are checked as
    /// strictly as large ones. A wrong scale or sign, a missing term or a wrong element of the sample all give a large error.
    /// </para>
    /// <para>
    /// The contract is checked too: <see cref="ILayer.Forward"/> must write the whole output; <see cref="ILayer.Backward"/>
    /// must overwrite the whole gradient by each input, add to the gradients of the parameters and accept null for the
    /// gradients that are not needed; neither of them may change the inputs, the parameters, the output or G.
    /// The pass is in the mode <see cref="Mode"/>, and its generator of the random values is reset before each forward
    /// pass: a layer such as dropout gets the same mask each time.
    /// </para>
    /// <para>
    /// A check is deterministic for the same <see cref="Seed"/>. It is slow: two forward passes per checked element, so it is
    /// meant for tests. During a check the inputs and the parameters of the layer change: other threads must not use them.
    /// </para>
    /// </remarks>
    public sealed class GradientChecker
    {
        // Keys of the derived streams of the generator (RandomGenerator.DeriveSeed)
        private const long OutputGradientPurpose = 0x2E5F_8A41_B7C3_9D06;
        private const long SamplePurpose = 0x51D9_03C6_E82A_74BF;
        private const long PassPurpose = 0x7A16_C4E9_3F50_B28D;

        /// <summary>
        /// The relative difference allowed between the values of <see cref="ILoss.Gradient"/> and <see cref="ILoss.Value"/>
        /// </summary>
        private const double ValueTolerance = 1e-9;

        private float _step = 1e-2f;
        private double _tolerance = 1e-2;
        private double _minimumMagnitude = 1e-6;
        private int _maxElementsPerTensor = 100;
        private PassMode _mode = PassMode.Training;

        /// <summary>
        /// The step h of the central difference, 0.01 by default. A smaller step gives more rounding error of float,
        /// a larger one — more error of the curvature. The values of an input must be farther than the step from a kink,
        /// for example from zero for ReLU, and from the regions where the function bends sharply on the scale of the step:
        /// the edge of the domain of a logarithm, probabilities near 0 and 1, a normalization of values with a small spread.
        /// There a smaller step is needed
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
        /// The largest allowed error of a tensor, 0.01 by default: the differences of float are noisy, so the tolerance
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
        /// The smallest denominator of the error of a tensor, 10⁻⁶ by default: below it the error is absolute.
        /// It protects from the division by zero when the gradients of a tensor are zero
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
        /// Mode of the pass, <see cref="PassMode.Training"/> by default. In <see cref="PassMode.Inference"/> the backward
        /// pass is called too: a layer that works differently in inference is checked in both modes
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
        /// Checks the gradients of <paramref name="layer"/> by all its inputs and by its distinct trainable parameters
        /// (<see cref="Parameter.Trainable"/>), frozen ones included, and the contract of <see cref="ILayer"/>
        /// </summary>
        /// <remarks>
        /// <para>
        /// The check calls <see cref="ILayer.Build"/> with the shapes of the inputs without the batch: a layer that is not
        /// built yet creates its parameters there, but nobody initializes them. So build and initialize the layer first:
        /// a check with parameters of zeros misses many errors.
        /// </para>
        /// <para>
        /// A parameter listed several times in <see cref="ILayer.Parameters"/> gets one gradient buffer for all its
        /// entries, as in a pass, and is checked once. The backward pass is called twice: with the buffers of zeros,
        /// whose values are checked, and with the buffers of the parameters filled with a constant and no gradients
        /// by the inputs, to check the accumulation.
        /// </para>
        /// <para>
        /// During the check the elements of the inputs and of the parameters are changed by the step; afterwards, also
        /// after an exception, they have their values again. <see cref="Parameter.Gradient"/> does not change: the layer
        /// gets other buffers. The exceptions of the layer pass through.
        /// </para>
        /// </remarks>
        /// <param name="layer">The layer, built and initialized</param>
        /// <param name="inputs">The inputs, with the batch as the first dimension; they must not overlap</param>
        /// <returns>Whether the check passed, the result of each tensor and the violations of the contract</returns>
        /// <exception cref="ArgumentNullException"><paramref name="layer"/>, <paramref name="inputs"/> or an input is null</exception>
        /// <exception cref="ArgumentException">There are no inputs, an input has no batch dimension, the batches differ,
        /// inputs overlap, or an element does not change by the step in float</exception>
        public GradientCheckResult CheckLayer(ILayer layer, IReadOnlyList<Tensor> inputs)
        {
            if (layer == null)
            {
                throw new ArgumentNullException(nameof(layer));
            }

            Shape[] exampleShapes = GetExampleShapes(inputs, out int batchSize);
            Shape outputShape = WithBatch(batchSize, layer.Build(exampleShapes));
            var pass = new LayerPass(layer, inputs, exampleShapes, batchSize, outputShape, _mode, Seed);
            var violations = new List<string>();

            // One buffer for each distinct trainable parameter, as in a pass
            IReadOnlyList<Parameter> parameters = layer.Parameters;
            var checkedParameters = new List<Parameter>();
            var checkedNames = new List<string>();
            var buffers = new Dictionary<Parameter, Tensor>();
            for (int index = 0; index < parameters.Count; index++)
            {
                Parameter parameter = parameters[index];
                if (parameter.Trainable && !buffers.ContainsKey(parameter))
                {
                    buffers.Add(parameter, new Tensor(parameter.Shape));
                    checkedParameters.Add(parameter);
                    checkedNames.Add(FormattableString.Invariant($"parameter {index} ({parameter.Name})"));
                }
            }

            // The analytic gradients: the gradients by the inputs start as NaN, so the layer must overwrite them
            var inputGradients = new Tensor?[inputs.Count];
            for (int index = 0; index < inputs.Count; index++)
            {
                var gradient = new Tensor(inputs[index].Shape);
                gradient.Fill(float.NaN);
                inputGradients[index] = gradient;
            }

            var snapshot = new Snapshot(inputs, parameters);
            pass.Forward();
            snapshot.Check("Forward", pass, violations);
            CheckFinite(pass.Output, "The output of Forward", "an element is not written, or it overflows", violations);
            snapshot.TakeOutput(pass);

            pass.Backward(inputGradients, GetBuffers(parameters, buffers));
            snapshot.Check("Backward", pass, violations);
            for (int index = 0; index < inputs.Count; index++)
            {
                CheckFinite(inputGradients[index]!, "The gradient by input " + index.ToString(CultureInfo.InvariantCulture),
                    "Backward must overwrite each element", violations);
            }

            CheckAccumulation(pass, inputs.Count, parameters, buffers, checkedParameters, checkedNames, violations);

            // The numeric gradients
            var results = new List<GradientCheckTensorResult>();
            var sampleRandom = new RandomGenerator(RandomGenerator.DeriveSeed(Seed, SamplePurpose));
            for (int index = 0; index < inputs.Count; index++)
            {
                string name = "input " + index.ToString(CultureInfo.InvariantCulture);
                results.Add(CheckTensor(pass.Loss, inputs[index], inputGradients[index]!, name, nameof(inputs), sampleRandom));
            }

            for (int index = 0; index < checkedParameters.Count; index++)
            {
                Parameter parameter = checkedParameters[index];
                results.Add(CheckTensor(pass.Loss, parameter.Value, buffers[parameter], checkedNames[index], nameof(layer), sampleRandom));
            }

            return new GradientCheckResult(_tolerance, results, violations);
        }

        /// <summary>
        /// Checks the gradient of <paramref name="loss"/> by the predicted values and the contract of <see cref="ILoss"/>
        /// </summary>
        /// <remarks>
        /// <para>
        /// The loss is the scalar itself: the numeric gradient is computed by <see cref="ILoss.Value"/>, without G.
        /// The predicted values must be farther than the step from a kink of the loss, for example from the expected
        /// values for <see cref="Loss.MeanAbsoluteError()"/>. <see cref="Mode"/> does not matter here.
        /// </para>
        /// <para>
        /// The contract: <see cref="ILoss.Gradient"/> must overwrite the whole gradient, which starts as NaN, and return
        /// the value of <see cref="ILoss.Value"/> with the relative error at most 10⁻⁹ (the absolute one below
        /// <see cref="MinimumMagnitude"/>): both are computed in double from the same data, so only the order of the sums
        /// may differ, and not <see cref="Tolerance"/>, which is for the noisy differences of float. The value must be finite;
        /// neither method may change the predicted or the expected values.
        /// </para>
        /// <para>
        /// During the check the predicted values are changed by the step; afterwards, also after an exception, they have
        /// their values again. The exceptions of the loss pass through.
        /// </para>
        /// </remarks>
        /// <param name="loss">The loss</param>
        /// <param name="predicted">The predicted values, with the batch as the first dimension</param>
        /// <param name="expected">The expected values; they must not overlap the predicted ones</param>
        /// <returns>Whether the check passed, the result of the predicted values ("predicted") and the violations of the contract</returns>
        /// <exception cref="ArgumentNullException">An argument is null</exception>
        /// <exception cref="ArgumentException">The tensors overlap, or an element does not change by the step in float</exception>
        public GradientCheckResult CheckLoss(ILoss loss, Tensor predicted, Tensor expected)
        {
            if (loss == null)
            {
                throw new ArgumentNullException(nameof(loss));
            }

            if (predicted == null)
            {
                throw new ArgumentNullException(nameof(predicted));
            }

            if (expected == null)
            {
                throw new ArgumentNullException(nameof(expected));
            }

            if (predicted.Data.Overlaps(expected.Data))
            {
                throw new ArgumentException(
                    "The expected values overlap the predicted ones: the check changes the predicted values, so give them separate tensors.",
                    nameof(expected));
            }

            var violations = new List<string>();
            float[] predictedValues = predicted.ToArray();
            float[] expectedValues = expected.ToArray();

            double value = loss.Value(predicted, expected);
            CheckUnchanged("Value", predictedValues, expectedValues, predicted, expected, violations);

            var gradient = new Tensor(predicted.Shape);
            gradient.Fill(float.NaN);
            double gradientValue = loss.Gradient(predicted, expected, gradient);
            CheckUnchanged("Gradient", predictedValues, expectedValues, predicted, expected, violations);

            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                violations.Add(FormattableString.Invariant($"The value of the loss is {value}: it must be finite for the check."));
            }
            else if (!(Math.Abs(gradientValue - value) <= ValueTolerance * Math.Max(Math.Max(Math.Abs(value), Math.Abs(gradientValue)), _minimumMagnitude)))
            {
                violations.Add(FormattableString.Invariant($"Gradient returns {gradientValue:G9}, Value — {value:G9}: Gradient must return the value of the loss."));
            }

            CheckFinite(gradient, "The gradient", "Gradient must overwrite each element", violations);

            var sampleRandom = new RandomGenerator(RandomGenerator.DeriveSeed(Seed, SamplePurpose));
            GradientCheckTensorResult result = CheckTensor(
                () => loss.Value(predicted, expected), predicted, gradient, "predicted", nameof(predicted), sampleRandom);
            return new GradientCheckResult(_tolerance, new[] { result }, violations);
        }

        private static void CheckUnchanged(
            string method, float[] predictedValues, float[] expectedValues, Tensor predicted, Tensor expected, List<string> violations)
        {
            if (!predictedValues.AsSpan().SequenceEqual(predicted.Data))
            {
                violations.Add($"{method} changed the predicted values: a loss may change only the gradient.");
            }

            if (!expectedValues.AsSpan().SequenceEqual(expected.Data))
            {
                violations.Add($"{method} changed the expected values: a loss may change only the gradient.");
            }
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

                for (int other = 0; other < index; other++)
                {
                    if (input.Data.Overlaps(inputs[other].Data))
                    {
                        throw new ArgumentException(
                            $"Inputs {other} and {index} overlap: the gradient of a shared tensor is the sum of both, so give the inputs separate tensors.",
                            nameof(inputs));
                    }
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

        private static Tensor?[] GetBuffers(IReadOnlyList<Parameter> parameters, Dictionary<Parameter, Tensor> buffers)
        {
            var result = new Tensor?[parameters.Count];
            for (int index = 0; index < parameters.Count; index++)
            {
                if (buffers.TryGetValue(parameters[index], out Tensor? buffer))
                {
                    result[index] = buffer;
                }
            }

            return result;
        }

        private static void CheckFinite(Tensor tensor, string what, string hint, List<string> violations)
        {
            ReadOnlySpan<float> data = tensor.Data;
            for (int index = 0; index < data.Length; index++)
            {
                if (float.IsNaN(data[index]) || float.IsInfinity(data[index]))
                {
                    violations.Add($"{what} is {data[index].ToString(CultureInfo.InvariantCulture)} at {tensor.Shape.FormatIndices(index)}: {hint}.");
                    return;
                }
            }
        }

        /// <summary>
        /// The second backward pass: the buffers of the parameters start as P = 1 + max |g|, and no gradients by the inputs
        /// are needed. A layer that adds gives P + g; one that overwrites gives g, which differs by P
        /// </summary>
        private void CheckAccumulation(
            LayerPass pass,
            int inputCount,
            IReadOnlyList<Parameter> parameters,
            Dictionary<Parameter, Tensor> buffers,
            List<Parameter> checkedParameters,
            List<string> checkedNames,
            List<string> violations)
        {
            var filled = new Dictionary<Parameter, Tensor>();
            var starts = new Dictionary<Parameter, float>();
            foreach (Parameter parameter in checkedParameters)
            {
                float start = 1;
                foreach (float value in buffers[parameter].Data)
                {
                    if (!float.IsNaN(value) && !float.IsInfinity(value))
                    {
                        start = Math.Max(start, 1 + Math.Abs(value));
                    }
                }

                var buffer = new Tensor(parameter.Shape);
                buffer.Fill(start);
                filled.Add(parameter, buffer);
                starts.Add(parameter, start);
            }

            pass.Forward();
            pass.Backward(new Tensor?[inputCount], GetBuffers(parameters, filled));

            for (int index = 0; index < checkedParameters.Count; index++)
            {
                Parameter parameter = checkedParameters[index];
                float start = starts[parameter];
                ReadOnlySpan<float> expected = buffers[parameter].Data;
                ReadOnlySpan<float> actual = filled[parameter].Data;
                for (int element = 0; element < expected.Length; element++)
                {
                    if (!(Math.Abs((double)actual[element] - start - expected[element]) <= _tolerance * start))
                    {
                        violations.Add(FormattableString.Invariant(
                            $"Backward does not add to the gradient of {checkedNames[index]}: with {start:G7} in the buffer it gives {actual[element]:G7} at {parameter.Shape.FormatIndices(element)}, with 0 — {expected[element]:G7}."));
                        break;
                    }
                }
            }
        }

        /// <summary>
        /// The indices of the checked elements, in order: all of them or a random sample of distinct ones
        /// (Floyd's algorithm: memory for the sample only)
        /// </summary>
        private int[] Sample(int count, RandomGenerator random)
        {
            int size = Math.Min(count, _maxElementsPerTensor);
            int[] sample = new int[size];
            if (size == count)
            {
                for (int index = 0; index < count; index++)
                {
                    sample[index] = index;
                }

                return sample;
            }

            var chosen = new HashSet<int>();
            for (int last = count - size; last < count; last++)
            {
                int candidate = random.NextInt(0, last + 1);
                chosen.Add(chosen.Contains(candidate) ? last : candidate);
            }

            chosen.CopyTo(sample);
            Array.Sort(sample);
            return sample;
        }

        private GradientCheckTensorResult CheckTensor(Func<double> loss, Tensor values, Tensor analytic, string name, string paramName, RandomGenerator random)
        {
            double differenceSquares = 0;
            double analyticSquares = 0;
            double numericSquares = 0;
            int[] sample = Sample(values.ElementCount, random);
            int worstElement = sample[0];
            double worstDifference = -1;
            double worstAnalytic = 0;
            double worstNumeric = 0;

            foreach (int index in sample)
            {
                float original = values.Data[index];
                double lossPlus;
                double lossMinus;
                float plus;
                float minus;
                try
                {
                    // The stored values: the real arguments of L, rounded to float
                    values.Data[index] = original + _step;
                    plus = values.Data[index];
                    values.Data[index] = original - _step;
                    minus = values.Data[index];
                    if (plus == original || minus == original)
                    {
                        throw new ArgumentException(
                            FormattableString.Invariant($"{name} {values.Shape.FormatIndices(index)} = {original:G9} does not change by the step {_step:G3} in float: use a larger step or smaller values."),
                            paramName);
                    }

                    values.Data[index] = plus;
                    lossPlus = loss();
                    values.Data[index] = minus;
                    lossMinus = loss();
                }
                finally
                {
                    values.Data[index] = original;
                }

                double numeric = (lossPlus - lossMinus) / ((double)plus - minus);
                double analyticValue = analytic.Data[index];
                double difference = Math.Abs(analyticValue - numeric);
                differenceSquares += difference * difference;
                analyticSquares += analyticValue * analyticValue;
                numericSquares += numeric * numeric;
                // NaN is the worst, and it stays the worst
                if (!double.IsNaN(worstDifference) && !(difference <= worstDifference))
                {
                    worstDifference = difference;
                    worstElement = index;
                    worstAnalytic = analyticValue;
                    worstNumeric = numeric;
                }
            }

            double scale = Math.Max(Math.Max(Math.Sqrt(analyticSquares), Math.Sqrt(numericSquares)), _minimumMagnitude);
            double error = Math.Sqrt(differenceSquares) / scale;
            if (double.IsNaN(error) || double.IsInfinity(error))
            {
                error = double.PositiveInfinity;
            }

            return new GradientCheckTensorResult(
                name, error, sample.Length, Array.AsReadOnly(values.Shape.GetIndices(worstElement)), worstAnalytic, worstNumeric);
        }

        /// <summary>
        /// Copies of the inputs, the parameters, the output and G: neither pass may change them
        /// </summary>
        private sealed class Snapshot
        {
            private readonly IReadOnlyList<Tensor> _inputs;
            private readonly IReadOnlyList<Parameter> _parameters;
            private readonly float[][] _inputValues;
            private readonly float[][] _parameterValues;
            private float[]? _output;
            private float[]? _outputGradient;

            public Snapshot(IReadOnlyList<Tensor> inputs, IReadOnlyList<Parameter> parameters)
            {
                _inputs = inputs;
                _parameters = parameters;
                _inputValues = new float[inputs.Count][];
                for (int index = 0; index < inputs.Count; index++)
                {
                    _inputValues[index] = inputs[index].ToArray();
                }

                _parameterValues = new float[parameters.Count][];
                for (int index = 0; index < parameters.Count; index++)
                {
                    _parameterValues[index] = parameters[index].Value.ToArray();
                }
            }

            public void TakeOutput(LayerPass pass)
            {
                _output = pass.Output.ToArray();
                _outputGradient = pass.OutputGradient.ToArray();
            }

            public void Check(string method, LayerPass pass, List<string> violations)
            {
                for (int index = 0; index < _inputs.Count; index++)
                {
                    Check(method, _inputValues[index], _inputs[index], "input " + index.ToString(CultureInfo.InvariantCulture), violations);
                }

                for (int index = 0; index < _parameters.Count; index++)
                {
                    Check(method, _parameterValues[index], _parameters[index].Value,
                        FormattableString.Invariant($"parameter {index} ({_parameters[index].Name})"), violations);
                }

                if (_output != null && _outputGradient != null)
                {
                    Check(method, _output, pass.Output, "the output", violations);
                    Check(method, _outputGradient, pass.OutputGradient, "the gradient by the output", violations);
                }
            }

            private static void Check(string method, float[] expected, Tensor actual, string what, List<string> violations)
            {
                if (!expected.AsSpan().SequenceEqual(actual.Data))
                {
                    violations.Add($"{method} changed {what}: the layer may change only the tensors that it writes.");
                }
            }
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

            public LayerPass(ILayer layer, IReadOnlyList<Tensor> inputs, Shape[] exampleShapes, int batchSize, Shape outputShape, PassMode mode, long seed)
            {
                _layer = layer;
                _inputs = inputs;
                _state = layer.CreateState(exampleShapes, batchSize);
                _passSeed = RandomGenerator.DeriveSeed(seed, PassPurpose);
                _context = new PassContext(mode, new RandomGenerator(_passSeed));
                Output = new Tensor(outputShape);
                OutputGradient = new Tensor(outputShape);
                new RandomGenerator(RandomGenerator.DeriveSeed(seed, OutputGradientPurpose)).FillNormal(OutputGradient.Data, 0, 1);
            }

            public Tensor Output { get; }

            public Tensor OutputGradient { get; }

            /// <summary>
            /// L = Σ y ⊙ G, summed in double
            /// </summary>
            public double Loss()
            {
                Forward();
                ReadOnlySpan<float> y = Output.Data;
                ReadOnlySpan<float> g = OutputGradient.Data;
                double sum = 0;
                for (int index = 0; index < y.Length; index++)
                {
                    sum += (double)y[index] * g[index];
                }

                return sum;
            }

            /// <summary>
            /// The forward pass with the generator reset and the output filled with NaN: the layer must write it all
            /// </summary>
            public void Forward()
            {
                _context.Random.Reset(_passSeed);
                Output.Fill(float.NaN);
                _layer.Forward(_inputs, Output, _state, _context);
            }

            public void Backward(Tensor?[] inputGradients, Tensor?[] parameterGradients)
            {
                _layer.Backward(_inputs, Output, OutputGradient, inputGradients, parameterGradients, _state, _context);
            }
        }
    }
}
