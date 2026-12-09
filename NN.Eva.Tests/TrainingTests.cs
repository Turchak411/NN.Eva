using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NN.Eva.Layers;
using NN.Eva.Losses;
using NN.Eva.Optimizers;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    /// <summary>
    /// The first training: layers connected by hand (<see cref="ManualChain"/>), a loss and an optimizer
    /// (docs/GENERATIVE_PLAN.md, 1.8)
    /// </summary>
    public class TrainingTests
    {
        private static readonly Tensor XorInputs = new Tensor(new Shape(4, 2), new float[] { 0, 0, 0, 1, 1, 0, 1, 1 });
        private static readonly Tensor XorTargets = new Tensor(new Shape(4, 1), new float[] { 0, 1, 1, 0 });

        private static IEnumerable<TestCaseData> XorCases()
        {
            // At most 300 steps of 10 seeds for SGD, 250 for Adam; the limit has a margin
            for (long seed = 1; seed <= 5; seed++)
            {
                yield return new TestCaseData("Sgd", seed).SetArgDisplayNames("Sgd", seed.ToString(CultureInfo.InvariantCulture));
                yield return new TestCaseData("Adam", seed).SetArgDisplayNames("Adam", seed.ToString(CultureInfo.InvariantCulture));
            }
        }

        [TestCaseSource(nameof(XorCases))]
        public void Xor_TwoDenseWithTanh_LearnsToZeroLoss(string optimizerName, long seed)
        {
            IOptimizer optimizer = optimizerName == "Sgd" ? new Sgd(0.2) : new Adam(0.05);
            var chain = new ManualChain(new Shape(2), batchSize: 4, seed, new Dense(4), Activation.Tanh, new Dense(1));

            OneBatchOverfit.AssertReaches(() => chain.TrainStep(XorInputs, XorTargets, Loss.MeanSquaredError(), optimizer), target: 1e-6, maxSteps: 1000);

            float[] outputs = chain.Forward(XorInputs).ToArray();
            Assert.That(outputs, Is.EqualTo(XorTargets.ToArray()).Within(0.01));
        }

        [Test]
        public void Xor_SameSeed_SameWeights()
        {
            float[] Train()
            {
                var chain = new ManualChain(new Shape(2), batchSize: 4, seed: 7, new Dense(4), Activation.Tanh, new Dense(1));
                var optimizer = new Adam(0.05);
                for (int step = 0; step < 50; step++)
                {
                    chain.TrainStep(XorInputs, XorTargets, Loss.MeanSquaredError(), optimizer);
                }

                return chain.Parameters.SelectMany(parameter => parameter.Value.ToArray()).ToArray();
            }

            float[] first = Train();
            Assert.That(Train(), Is.EqualTo(first));
        }

        [Test]
        public void OverfitOneBatch_Regression()
        {
            var random = new RandomGenerator(11);
            var inputs = new Tensor(new Shape(16, 6));
            var targets = new Tensor(new Shape(16, 3));
            random.FillNormal(inputs.Data, 0, 1);
            random.FillNormal(targets.Data, 0, 1);
            var chain = new ManualChain(new Shape(6), batchSize: 16, seed: 1, new Dense(32), Activation.Tanh, new Dense(32), Activation.Tanh, new Dense(3));
            var optimizer = new Adam(0.01);

            OneBatchOverfit.AssertReaches(() => chain.TrainStep(inputs, targets, Loss.MeanSquaredError(), optimizer), target: 1e-4, maxSteps: 2000);
        }

        [Test]
        public void OverfitOneBatch_Classification()
        {
            // 16 sequences of 3 positions with random classes: the cross-entropy by positions [batch, time]
            var random = new RandomGenerator(12);
            var inputs = new Tensor(new Shape(16, 3, 6));
            var classes = new Tensor(new Shape(16, 3));
            random.FillNormal(inputs.Data, 0, 1);
            for (int i = 0; i < classes.ElementCount; i++)
            {
                classes.Data[i] = random.NextInt(5);
            }

            var chain = new ManualChain(new Shape(3, 6), batchSize: 16, seed: 2, new Dense(32), Activation.Relu, new Dense(5));
            var optimizer = new Adam(0.01);

            OneBatchOverfit.AssertReaches(() => chain.TrainStep(inputs, classes, Loss.CrossEntropy(), optimizer), target: 1e-3, maxSteps: 2000);
        }

        [Test]
        public void OverfitOneBatch_FindsWrongGradient()
        {
            // The step goes up the gradient, as with a wrong sign of a derivative: the loss does not reach the target
            var chain = new ManualChain(new Shape(2), batchSize: 4, seed: 1, new Dense(4), Activation.Tanh, new Dense(1));
            var optimizer = new GradientAscent(0.2);

            (int steps, double first, double last) = OneBatchOverfit.Run(
                () => chain.TrainStep(XorInputs, XorTargets, Loss.MeanSquaredError(), optimizer), target: 1e-6, maxSteps: 300);

            Assert.That(steps, Is.EqualTo(-1));
            Assert.That(last, Is.NaN.Or.GreaterThan(first), "the loss grows until it overflows");
        }

        [Test]
        public void OverfitOneBatch_StopsAtNaN()
        {
            int calls = 0;
            (int steps, _, double last) = OneBatchOverfit.Run(
                () =>
                {
                    calls++;
                    return double.NaN;
                },
                target: 1,
                maxSteps: 10);

            Assert.That(steps, Is.EqualTo(-1));
            Assert.That(last, Is.NaN);
            Assert.That(calls, Is.EqualTo(1));
        }

        [Test]
        public void FrozenLayer_NotChanged_OtherTrained()
        {
            var first = new Dense(4);
            var chain = new ManualChain(new Shape(2), batchSize: 4, seed: 3, first, Activation.Tanh, new Dense(1));
            foreach (Parameter parameter in first.Parameters)
            {
                parameter.Frozen = true;
            }

            float[] frozen = first.Weights.Value.ToArray();
            Parameter last = chain.Parameters[chain.Parameters.Count - 2];
            float[] trained = last.Value.ToArray();
            var optimizer = new Adam(0.05);
            double before = chain.TrainStep(XorInputs, XorTargets, Loss.MeanSquaredError(), optimizer);
            for (int step = 0; step < 20; step++)
            {
                chain.TrainStep(XorInputs, XorTargets, Loss.MeanSquaredError(), optimizer);
            }

            Assert.That(first.Weights.Value.ToArray(), Is.EqualTo(frozen));
            Assert.That(last.Value.ToArray(), Is.Not.EqualTo(trained));
            Assert.That(chain.TrainStep(XorInputs, XorTargets, Loss.MeanSquaredError(), optimizer), Is.LessThan(before));
        }

        /// <summary>
        /// An optimizer of the user: a broken one that adds the gradient
        /// </summary>
        private sealed class GradientAscent : IOptimizer
        {
            public GradientAscent(double learningRate)
            {
                LearningRate = learningRate;
            }

            public double LearningRate { get; set; }

            public void Step(IReadOnlyList<Parameter> parameters)
            {
                foreach (Parameter parameter in parameters)
                {
                    Span<float> value = parameter.Value.Data;
                    ReadOnlySpan<float> gradient = parameter.Gradient.Data;
                    for (int i = 0; i < value.Length; i++)
                    {
                        value[i] += (float)(LearningRate * gradient[i]);
                    }
                }
            }
        }
    }
}
