using System;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    public class ShapeTests
    {
        [Test]
        public void Constructor_Dimensions_RankSizesAndElementCount()
        {
            var shape = new Shape(2, 3, 4);

            Assert.That(shape.Rank, Is.EqualTo(3));
            Assert.That(shape.ElementCount, Is.EqualTo(24));
            Assert.That(shape.Dimensions.ToArray(), Is.EqualTo(new[] { 2, 3, 4 }));
            Assert.That(shape[0], Is.EqualTo(2));
            Assert.That(shape[2], Is.EqualTo(4));
        }

        [Test]
        public void Constructor_ArrayChangedAfterwards_ShapeUnchanged()
        {
            int[] dimensions = { 32, 784 };
            var shape = new Shape(dimensions);

            dimensions[0] = 1;

            Assert.That(shape[0], Is.EqualTo(32));
        }

        [TestCase(0)]
        [TestCase(-1)]
        public void Constructor_ZeroOrNegativeDimension_Throws(int size)
        {
            var exception = Assert.Throws<ArgumentException>(() => _ = new Shape(3, size));

            Assert.That(exception!.Message, Does.Contain("Dimension 1").And.Contain($"[3, {size}]"));
        }

        [Test]
        public void Constructor_ZeroDimensionAndOverflowingOthers_ReportsZeroDimension()
        {
            // The sizes are checked before the product: the zero dimension is the reason, not 65536 · 65536
            var exception = Assert.Throws<ArgumentException>(() => _ = new Shape(0, 65536, 65536));

            Assert.That(exception!.Message, Does.Contain("Dimension 0"));
        }

        [Test]
        public void Constructor_NoDimensions_IsScalar()
        {
            var shape = new Shape();

            Assert.That(shape.Rank, Is.Zero);
            Assert.That(shape.ElementCount, Is.EqualTo(1));
            Assert.That(shape.ToString(), Is.EqualTo("[]"));
            Assert.That(shape, Is.EqualTo(Shape.Scalar));
            Assert.That(shape.GetHashCode(), Is.EqualTo(Shape.Scalar.GetHashCode()));
            Assert.That(shape == new Shape(1), Is.False);
            Assert.That(Shape.Scalar.Rank, Is.Zero);
            Assert.That(shape.GetOffset(ReadOnlySpan<int>.Empty), Is.Zero);
            Assert.That(() => shape.GetOffset(0), Throws.ArgumentException.With.Message.StartsWith("The shape [] of rank 0 needs 0 indices, 1 given."));
            Assert.That(() => shape[0], Throws.TypeOf<ArgumentOutOfRangeException>().With.Message.StartsWith("The shape [] has no dimension 0."));
            Assert.That(() => shape.WithDimension(0, 2), Throws.TypeOf<ArgumentOutOfRangeException>());
        }

        [Test]
        public void ScalarTensor_OneElement_NoSlice()
        {
            var tensor = new Tensor(Shape.Scalar, new float[] { 2.5f });

            Assert.That(tensor.ElementCount, Is.EqualTo(1));
            Assert.That(tensor.ToArray(), Is.EqualTo(new[] { 2.5f }));
            Assert.That(tensor.Reshape(1).ToArray(), Is.EqualTo(new[] { 2.5f }));
            Assert.That(new Tensor(new Shape(1)).Reshape(Shape.Scalar).Shape, Is.EqualTo(Shape.Scalar));
            Assert.That(() => tensor.Slice(0, 1), Throws.InvalidOperationException.With.Message.EqualTo("A tensor of rank 0 has no first dimension to slice."));
            Assert.That(() => tensor[0], Throws.ArgumentException);
        }

        [Test]
        public void Constructor_Null_Throws()
        {
            Assert.Throws<ArgumentNullException>(() => _ = new Shape(null!));
        }

        [Test]
        public void Constructor_MoreElementsThanIntMaxValue_Throws()
        {
            // 65536 · 65536 = 2³² does not fit into int, and the product of two ints overflows to 0
            var exception = Assert.Throws<ArgumentException>(() => _ = new Shape(65536, 65536));

            Assert.That(exception!.Message, Does.Contain("more than"));
        }

        [Test]
        public void Constructor_IntMaxValueElements_Allowed()
        {
            Assert.That(new Shape(int.MaxValue).ElementCount, Is.EqualTo(int.MaxValue));
        }

        [Test]
        public void GetStride_ProductOfFollowingDimensions()
        {
            var shape = new Shape(2, 3, 4);

            Assert.That(shape.GetStride(0), Is.EqualTo(12));
            Assert.That(shape.GetStride(1), Is.EqualTo(4));
            Assert.That(shape.GetStride(2), Is.EqualTo(1));
        }

        [Test]
        public void GetOffset_AllIndices_RowMajorOrder()
        {
            // The last dimension changes the fastest: the offsets of the nested loops go 0, 1, 2, ...
            var shape = new Shape(2, 3, 4, 5);
            int expected = 0;

            for (int i0 = 0; i0 < 2; i0++)
            {
                for (int i1 = 0; i1 < 3; i1++)
                {
                    for (int i2 = 0; i2 < 4; i2++)
                    {
                        for (int i3 = 0; i3 < 5; i3++)
                        {
                            Assert.That(shape.GetOffset(i0, i1, i2, i3), Is.EqualTo(expected));
                            Assert.That(shape.GetOffset(new[] { i0, i1, i2, i3 }), Is.EqualTo(expected));
                            expected++;
                        }
                    }
                }
            }

            Assert.That(expected, Is.EqualTo(shape.ElementCount));
        }

        [Test]
        public void GetOffset_LowerRanks_RowMajorOrder()
        {
            Assert.That(new Shape(7).GetOffset(5), Is.EqualTo(5));
            Assert.That(new Shape(3, 7).GetOffset(2, 5), Is.EqualTo(2 * 7 + 5));
            Assert.That(new Shape(2, 3, 7).GetOffset(1, 2, 5), Is.EqualTo(1 * 21 + 2 * 7 + 5));
        }

        [TestCase(-1, 0, "i0")]
        [TestCase(2, 0, "i0")]
        [TestCase(0, -1, "i1")]
        [TestCase(0, 3, "i1")]
        public void GetOffset_IndexOutsideDimension_ThrowsNamingTheIndex(int i0, int i1, string parameter)
        {
            var shape = new Shape(2, 3);

            var exception = Assert.Throws<ArgumentOutOfRangeException>(() => shape.GetOffset(i0, i1));
            Assert.That(exception!.ParamName, Is.EqualTo(parameter));
            Assert.That(exception.Message, Does.Contain("[2, 3]"));

            exception = Assert.Throws<ArgumentOutOfRangeException>(() => shape.GetOffset(new[] { i0, i1 }));
            Assert.That(exception!.ParamName, Is.EqualTo("indices"));
        }

        [Test]
        public void GetOffset_IndexOutsideDimensionOfRank4_NamesTheIndex()
        {
            var shape = new Shape(2, 3, 4, 5);

            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => shape.GetOffset(0, 0, 4, 0))!.ParamName, Is.EqualTo("i2"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => shape.GetOffset(0, 0, 0, 5))!.ParamName, Is.EqualTo("i3"));
        }

        [Test]
        public void GetOffset_WrongNumberOfIndices_Throws()
        {
            var shape = new Shape(2, 3);

            var exception = Assert.Throws<ArgumentException>(() => shape.GetOffset(1));
            Assert.That(exception!.Message, Does.Contain("[2, 3] of rank 2 needs 2 indices, 1 given"));

            Assert.Throws<ArgumentException>(() => shape.GetOffset(1, 1, 1));
            Assert.That(Assert.Throws<ArgumentException>(() => shape.GetOffset(new[] { 1, 1, 1 }))!.ParamName, Is.EqualTo("indices"));
            Assert.That(Assert.Throws<ArgumentException>(() => new Shape(3).GetOffset(0, 0))!.Message, Does.Contain("needs 1 index, 2 given"));
        }

        [TestCase(-1)]
        [TestCase(2)]
        public void Indexer_NoSuchAxis_Throws(int axis)
        {
            var shape = new Shape(2, 3);

            Assert.Throws<ArgumentOutOfRangeException>(() => _ = shape[axis]);
            Assert.Throws<ArgumentOutOfRangeException>(() => shape.GetStride(axis));
            Assert.Throws<ArgumentOutOfRangeException>(() => shape.WithDimension(axis, 1));
        }

        [Test]
        public void WithDimension_NewShape_OriginalUnchanged()
        {
            var shape = new Shape(32, 784);

            Shape smaller = shape.WithDimension(0, 10);

            Assert.That(smaller, Is.EqualTo(new Shape(10, 784)));
            Assert.That(smaller.ElementCount, Is.EqualTo(7840));
            Assert.That(shape, Is.EqualTo(new Shape(32, 784)));
        }

        [TestCase(0)]
        [TestCase(-3)]
        public void WithDimension_ZeroOrNegativeSize_ThrowsNamingSizeAndOriginalShape(int size)
        {
            var exception = Assert.Throws<ArgumentException>(() => new Shape(32, 784).WithDimension(0, size));

            Assert.That(exception!.ParamName, Is.EqualTo("size"));
            Assert.That(exception.Message, Does.Contain("[32, 784]"));
        }

        [Test]
        public void WithDimension_MoreElementsThanIntMaxValue_ThrowsNamingSize()
        {
            var exception = Assert.Throws<ArgumentException>(() => new Shape(1, 1000).WithDimension(0, int.MaxValue));

            Assert.That(exception!.ParamName, Is.EqualTo("size"));
            Assert.That(exception.Message, Does.Contain("more than"));
        }

        [Test]
        public void Equals_SameDimensions_EqualWithEqualHashes()
        {
            var first = new Shape(32, 784);
            var second = new Shape(32, 784);

            Assert.That(first.Equals(second), Is.True);
            Assert.That(first.Equals((object)second), Is.True);
            Assert.That(first == second, Is.True);
            Assert.That(first != second, Is.False);
            Assert.That(first.GetHashCode(), Is.EqualTo(second.GetHashCode()));
            Assert.That(first.Equals(first), Is.True);
        }

        [Test]
        public void Equals_DifferentDimensionsOrRank_NotEqual()
        {
            var shape = new Shape(32, 784);

            Assert.That(shape == new Shape(784, 32), Is.False);
            Assert.That(shape == new Shape(32, 784, 1), Is.False);
            Assert.That(shape != new Shape(32 * 784), Is.True);
        }

        [Test]
        public void Equals_Null_OnlyNullEqualsNull()
        {
            var shape = new Shape(1);
            Shape? none = null;

            Assert.That(shape.Equals(none), Is.False);
            Assert.That(shape == none, Is.False);
            Assert.That(none == shape, Is.False);
            Assert.That(none == null, Is.True);
        }

        [Test]
        public void ToString_DimensionsInBrackets()
        {
            Assert.That(new Shape(32, 784).ToString(), Is.EqualTo("[32, 784]"));
            Assert.That(new Shape(5).ToString(), Is.EqualTo("[5]"));
        }
    }
}
