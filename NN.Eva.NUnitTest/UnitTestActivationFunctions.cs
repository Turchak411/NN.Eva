using System;
using System.Collections.Generic;
using NN.Eva.Core;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;
using NN.Eva.Models;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Derivatives of the activation functions (4.2) and their use in BProp (4.3)
    /// </summary>
    public class UnitTestActivationFunctions
    {
        private static readonly double[] Points = { -4.0, -1.3, -0.2, 0.35, 1.0, 2.7 };

        private const double Step = 1e-5;

        private const double Tolerance = 1e-7;

        private static IEnumerable<TestCaseData> Functions()
        {
            yield return new TestCaseData(new ActivationSigmoid { Alpha = 1 }).SetName("Sigmoid α=1");
            yield return new TestCaseData(new ActivationSigmoid { Alpha = 2 }).SetName("Sigmoid α=2");
            yield return new TestCaseData(new ActivationHyperbolicTangent()).SetName("HyperbolicTangent");
            yield return new TestCaseData(new ActivationSoftPlus()).SetName("SoftPlus");
            yield return new TestCaseData(new ActivationElliott { Alpha = 1 }).SetName("Elliott α=1");
            yield return new TestCaseData(new ActivationElliott { Alpha = 2.5 }).SetName("Elliott α=2.5");
            yield return new TestCaseData(new ActivationElliottSymmetric { Alpha = 1 }).SetName("ElliottSymmetric α=1");
            yield return new TestCaseData(new ActivationElliottSymmetric { Alpha = 2.5 }).SetName("ElliottSymmetric α=2.5");
            yield return new TestCaseData(new ActivationLinear()).SetName("Linear");
        }

        private static double NumericalDerivative(Func<double, double> f, double x)
        {
            return (f(x + Step) - f(x - Step)) / (2 * Step);
        }

        [TestCaseSource(nameof(Functions))]
        public void Derivatives_EqualNumerical(IActivationFunction function)
        {
            foreach (double x in Points)
            {
                double expected = NumericalDerivative(function.ActivationFunction, x);

                ClassicAssert.AreEqual(expected, function.DerivativeFunction(x), Tolerance, $"DerivativeFunction({x})");

                // Derivative2Function takes the output y = f(x), RProp and BProp call it with the neuron's output:
                ClassicAssert.AreEqual(expected, function.Derivative2Function(function.ActivationFunction(x)), Tolerance,
                                $"Derivative2Function(f({x}))");
            }
        }

        [Test]
        public void LargeInputs_NoOverflow()
        {
            // Before: NaN for tanh at x > ~354, infinity for SoftPlus at x > ~709
            ClassicAssert.AreEqual(1.0, new ActivationHyperbolicTangent().ActivationFunction(400));
            ClassicAssert.AreEqual(-1.0, new ActivationHyperbolicTangent().ActivationFunction(-400));
            ClassicAssert.AreEqual(1000.0, new ActivationSoftPlus().ActivationFunction(1000));
            ClassicAssert.AreEqual(0.0, new ActivationSoftPlus().ActivationFunction(-1000), 1e-300);
            ClassicAssert.AreEqual(Math.Log(2), new ActivationSoftPlus().ActivationFunction(0), 1e-15);

#pragma warning disable CS0618 // ActivationTangent will be removed in 2.0
            var tangent = new ActivationTangent();
            ClassicAssert.AreEqual(1.0, tangent.ActivationFunction(400));
            ClassicAssert.AreEqual(1 - Math.Tanh(0.5) * Math.Tanh(0.5), tangent.DerivativeFunction(0.5), 1e-15);
            ClassicAssert.AreEqual(1 - 0.25, tangent.Derivative2Function(0.5), 1e-15);
#pragma warning restore CS0618
        }

        [TestCase(ActivationFunction.Sigmoid, 1.0)]
        [TestCase(ActivationFunction.Sigmoid, 2.0)]
        [TestCase(ActivationFunction.Th, 1.0)]
        [TestCase(ActivationFunction.SoftPlus, 1.0)]
        public void BPropNeuron_ErrorUsesDerivativeOfItsFunction(ActivationFunction type, double alpha)
        {
            // Before, the derivative in BProp was always the sigmoid's one
            double[] weights = { 0.3, -0.8 };
            double[] input = { 0.9, 0.4 };
            double offsetValue = 0.5, offsetWeight = -0.6;
            double rightAnswer = 0.7;

            var neuron = new Neuron((double[])weights.Clone(), offsetValue, offsetWeight, type, alpha);
            double output = neuron.Handle(input);
            neuron.CalcErrorForOutNeuron(rightAnswer);

            IActivationFunction function = ActivationFunctionFactory.Create(type, alpha);
            double z = weights[0] * input[0] + weights[1] * input[1] + offsetValue * offsetWeight;

            ClassicAssert.AreEqual(function.ActivationFunction(z), output, 1e-15);
            ClassicAssert.AreEqual((rightAnswer - output) * NumericalDerivative(function.ActivationFunction, z), neuron.Error, Tolerance);
        }
    }
}
