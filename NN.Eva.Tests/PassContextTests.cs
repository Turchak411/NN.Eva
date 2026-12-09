using System;
using NN.Eva.Layers;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    public class PassContextTests
    {
        [TestCase(PassMode.Training)]
        [TestCase(PassMode.Inference)]
        public void Constructor_KeepsModeAndRandom(PassMode mode)
        {
            var random = new RandomGenerator(1);

            var context = new PassContext(mode, random);

            Assert.That(context.Mode, Is.EqualTo(mode));
            Assert.That(context.Random, Is.SameAs(random));
        }

        [Test]
        public void Constructor_WrongArguments_Throws()
        {
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => _ = new PassContext((PassMode)2, new RandomGenerator(1)))!.ParamName,
                Is.EqualTo("mode"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => _ = new PassContext(PassMode.Training, null!))!.ParamName,
                Is.EqualTo("random"));
        }
    }
}
