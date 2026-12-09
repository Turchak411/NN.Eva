using System;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    public class ParameterTests
    {
        [Test]
        public void Constructor_ZerosOfShape_NotFrozen()
        {
            var parameter = new Parameter("weights", new Shape(3, 2));

            Assert.That(parameter.Name, Is.EqualTo("weights"));
            Assert.That(parameter.Shape, Is.EqualTo(new Shape(3, 2)));
            Assert.That(parameter.Value.Shape, Is.EqualTo(parameter.Shape));
            Assert.That(parameter.Gradient.Shape, Is.EqualTo(parameter.Shape));
            Assert.That(parameter.Value.ToArray(), Is.All.Zero);
            Assert.That(parameter.Gradient.ToArray(), Is.All.Zero);
            Assert.That(parameter.Frozen, Is.False);
        }

        [Test]
        public void ValueAndGradient_SeparateData()
        {
            var parameter = new Parameter("bias", new Shape(4));

            parameter.Value.Fill(1);

            Assert.That(parameter.Gradient.ToArray(), Is.All.Zero);
        }

        [Test]
        public void ZeroGradient_ClearsGradientOnly()
        {
            var parameter = new Parameter("weights", new Shape(2, 2));
            parameter.Value.Fill(3);
            parameter.Gradient.Fill(5);

            parameter.ZeroGradient();

            Assert.That(parameter.Gradient.ToArray(), Is.All.Zero);
            Assert.That(parameter.Value.ToArray(), Is.All.EqualTo(3f));
        }

        [Test]
        public void ToString_NameShapeAndFrozen()
        {
            var parameter = new Parameter("weights", new Shape(128, 784));

            Assert.That(parameter.ToString(), Is.EqualTo("weights [128, 784]"));

            parameter.Frozen = true;
            Assert.That(parameter.ToString(), Is.EqualTo("weights [128, 784] (frozen)"));
        }

        [TestCase("")]
        [TestCase("   ")]
        public void Constructor_EmptyName_Throws(string name)
        {
            var exception = Assert.Throws<ArgumentException>(() => _ = new Parameter(name, new Shape(1)));

            Assert.That(exception!.ParamName, Is.EqualTo("name"));
        }

        [Test]
        public void Constructor_Null_Throws()
        {
            Assert.That(Assert.Throws<ArgumentNullException>(() => _ = new Parameter(null!, new Shape(1)))!.ParamName, Is.EqualTo("name"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => _ = new Parameter("bias", null!))!.ParamName, Is.EqualTo("shape"));
        }
    }
}
