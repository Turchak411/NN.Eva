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

        [Test]
        public void Constructor_Short_ZerosInitializerTrainable()
        {
            var parameter = new Parameter("bias", new Shape(3));

            Assert.That(parameter.Initializer, Is.SameAs(Initializer.Zeros));
            Assert.That(parameter.FanIn, Is.EqualTo(1));
            Assert.That(parameter.FanOut, Is.EqualTo(1));
            Assert.That(parameter.Trainable, Is.True);
        }

        [Test]
        public void Constructor_Full_KeepsInitializerAndFans()
        {
            Initializer initializer = Initializer.HeNormal();

            var parameter = new Parameter("mean", new Shape(4), initializer, 6, 4, trainable: false);

            Assert.That(parameter.Initializer, Is.SameAs(initializer));
            Assert.That(parameter.FanIn, Is.EqualTo(6));
            Assert.That(parameter.FanOut, Is.EqualTo(4));
            Assert.That(parameter.Trainable, Is.False);
            Assert.That(parameter.Value.ToArray(), Is.All.Zero);
        }

        [Test]
        public void Constructor_Full_WrongArguments_Throws()
        {
            var shape = new Shape(2);

            Assert.That(Assert.Throws<ArgumentNullException>(() => _ = new Parameter("w", shape, null!, 1, 1))!.ParamName, Is.EqualTo("initializer"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => _ = new Parameter("w", shape, Initializer.Zeros, 0, 1))!.ParamName, Is.EqualTo("fanIn"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => _ = new Parameter("w", shape, Initializer.Zeros, 1, -1))!.ParamName, Is.EqualTo("fanOut"));
            Assert.That(Assert.Throws<ArgumentException>(() => _ = new Parameter(" ", shape, Initializer.Zeros, 1, 1))!.ParamName, Is.EqualTo("name"));
        }

        [Test]
        public void Initialize_ByInitializerWithFans()
        {
            var parameter = new Parameter("weights", new Shape(4, 6), Initializer.XavierUniform(), 6, 4);
            var expected = new Tensor(new Shape(4, 6));
            Initializer.XavierUniform().Initialize(expected, 6, 4, new RandomGenerator(9));

            parameter.Initialize(new RandomGenerator(9));

            Assert.That(parameter.Value.ToArray(), Is.EqualTo(expected.ToArray()));
            Assert.That(Assert.Throws<ArgumentNullException>(() => parameter.Initialize(null!))!.ParamName, Is.EqualTo("random"));
        }

        [Test]
        public void ToString_NotTrainable()
        {
            var parameter = new Parameter("mean", new Shape(4), Initializer.Zeros, 1, 1, trainable: false);

            Assert.That(parameter.ToString(), Is.EqualTo("mean [4] (not trainable)"));

            parameter.Frozen = true;
            Assert.That(parameter.ToString(), Is.EqualTo("mean [4] (not trainable) (frozen)"));
        }
    }
}
