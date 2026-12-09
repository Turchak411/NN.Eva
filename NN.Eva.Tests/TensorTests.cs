using System;
using System.Linq;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    public class TensorTests
    {
        /// <summary>
        /// Tensor whose element number i is i: the value of an element is its position in the data
        /// </summary>
        private static Tensor Sequence(params int[] dimensions)
        {
            var shape = new Shape(dimensions);
            return new Tensor(shape, Enumerable.Range(0, shape.ElementCount).Select(i => (float)i).ToArray());
        }

        [Test]
        public void Constructor_Shape_Zeros()
        {
            var tensor = new Tensor(new Shape(2, 3));

            Assert.That(tensor.Shape, Is.EqualTo(new Shape(2, 3)));
            Assert.That(tensor.ElementCount, Is.EqualTo(6));
            Assert.That(tensor.ToArray(), Is.All.EqualTo(0f));
        }

        [Test]
        public void Constructor_Values_Copied()
        {
            float[] values = { 1, 2, 3, 4 };
            var tensor = new Tensor(new Shape(2, 2), values);

            values[0] = 100;

            Assert.That(tensor.ToArray(), Is.EqualTo(new float[] { 1, 2, 3, 4 }));
        }

        [TestCase(5)]
        [TestCase(7)]
        public void Constructor_WrongNumberOfValues_Throws(int count)
        {
            var exception = Assert.Throws<ArgumentException>(() => _ = new Tensor(new Shape(2, 3), new float[count]));

            Assert.That(exception!.Message, Does.Contain($"{count} values").And.Contain("[2, 3]"));
        }

        [Test]
        public void Constructor_NullShape_Throws()
        {
            Assert.Throws<ArgumentNullException>(() => _ = new Tensor(null!));
        }

        [Test]
        public void Indexer_RowMajorPosition()
        {
            Assert.That(Sequence(7)[5], Is.EqualTo(5f));
            Assert.That(Sequence(3, 7)[2, 5], Is.EqualTo(2 * 7 + 5));
            Assert.That(Sequence(2, 3, 4)[1, 2, 3], Is.EqualTo(1 * 12 + 2 * 4 + 3));
            Assert.That(Sequence(2, 3, 4, 5)[1, 2, 3, 4], Is.EqualTo(1 * 60 + 2 * 20 + 3 * 5 + 4));
        }

        [Test]
        public void Indexer_Set_WritesIntoRowMajorPosition()
        {
            var rank1 = new Tensor(new Shape(7));
            var rank2 = new Tensor(new Shape(2, 3));
            var rank3 = new Tensor(new Shape(2, 3, 4));
            var rank4 = new Tensor(new Shape(2, 3, 4, 5));

            rank1[5] = 1;
            rank2[1, 2] = 2;
            rank3[1, 2, 3] = 3;
            rank4[1, 2, 3, 4] = 4;

            Assert.That(rank1.Data[5], Is.EqualTo(1f));
            Assert.That(rank2.Data[1 * 3 + 2], Is.EqualTo(2f));
            Assert.That(rank3.Data[1 * 12 + 2 * 4 + 3], Is.EqualTo(3f));
            Assert.That(rank4.Data[1 * 60 + 2 * 20 + 3 * 5 + 4], Is.EqualTo(4f));
        }

        [Test]
        public void Indexer_WrongRankOrIndex_Throws()
        {
            Tensor tensor = Sequence(2, 3);

            Assert.Throws<ArgumentException>(() => _ = tensor[1]);
            Assert.Throws<ArgumentException>(() => _ = tensor[1, 1, 1]);
            Assert.Throws<ArgumentOutOfRangeException>(() => _ = tensor[2, 0]);
            Assert.Throws<ArgumentOutOfRangeException>(() => tensor[0, 3] = 1);
        }

        [Test]
        public void Data_WindowIntoTheTensor()
        {
            var tensor = new Tensor(new Shape(2, 2));

            tensor.Data[3] = 5;

            Assert.That(tensor[1, 1], Is.EqualTo(5f));
            Assert.That(tensor.Data.Length, Is.EqualTo(4));
        }

        [Test]
        public void Reshape_SameElements_SharesData()
        {
            Tensor tensor = Sequence(2, 3, 4);

            Tensor view = tensor.Reshape(new Shape(2, 12));

            Assert.That(view.Shape, Is.EqualTo(new Shape(2, 12)));
            Assert.That(view[1, 11], Is.EqualTo(tensor[1, 2, 3]));

            view[0, 5] = -1;
            Assert.That(tensor[0, 1, 1], Is.EqualTo(-1f));

            tensor[1, 0, 0] = -2;
            Assert.That(view[1, 0], Is.EqualTo(-2f));
        }

        [Test]
        public void Reshape_Dimensions_SameAsShape()
        {
            Tensor tensor = Sequence(4, 6);

            Assert.That(tensor.Reshape(2, 3, 4).Shape, Is.EqualTo(new Shape(2, 3, 4)));
            Assert.That(tensor.Reshape(24).ToArray(), Is.EqualTo(tensor.ToArray()));
        }

        [Test]
        public void Reshape_DifferentElementCount_Throws()
        {
            Tensor tensor = Sequence(2, 3);

            var exception = Assert.Throws<ArgumentException>(() => tensor.Reshape(new Shape(2, 4)));

            Assert.That(exception!.Message, Does.Contain("[2, 3]").And.Contain("[2, 4]"));
            Assert.Throws<ArgumentNullException>(() => tensor.Reshape((Shape)null!));
        }

        [Test]
        public void Slice_PartOfFirstDimension_SharesData()
        {
            // Rows 0..3 of 3 values: 0 1 2 | 3 4 5 | 6 7 8 | 9 10 11
            Tensor tensor = Sequence(4, 3);

            Tensor slice = tensor.Slice(1, 2);

            Assert.That(slice.Shape, Is.EqualTo(new Shape(2, 3)));
            Assert.That(slice.ToArray(), Is.EqualTo(new float[] { 3, 4, 5, 6, 7, 8 }));
            Assert.That(slice.Data.Length, Is.EqualTo(6));

            slice[1, 2] = 100;
            Assert.That(tensor[2, 2], Is.EqualTo(100f));

            tensor[1, 0] = -1;
            Assert.That(slice[0, 0], Is.EqualTo(-1f));
        }

        [Test]
        public void Slice_OfSliceAndReshape_OffsetsAdd()
        {
            Tensor tensor = Sequence(6, 2, 2);

            Tensor inner = tensor.Slice(1, 4).Slice(2, 2);

            // Examples 3 and 4 of the batch: elements 12..19
            Assert.That(inner.ToArray(), Is.EqualTo(Enumerable.Range(12, 8).Select(i => (float)i).ToArray()));
            Assert.That(inner.Reshape(2, 4)[1, 3], Is.EqualTo(19f));
            Assert.That(tensor.Reshape(24).Slice(5, 3).ToArray(), Is.EqualTo(new float[] { 5, 6, 7 }));
        }

        [Test]
        public void Slice_OfSliceAndReshape_WritesReachTheTensor()
        {
            Tensor tensor = Sequence(6, 2, 2);
            Tensor inner = tensor.Slice(1, 4).Slice(2, 2);

            inner[1, 1, 1] = -5;
            inner.Reshape(2, 4)[0, 0] = -6;

            Assert.That(tensor[4, 1, 1], Is.EqualTo(-5f));
            Assert.That(tensor[3, 0, 0], Is.EqualTo(-6f));
        }

        [Test]
        public void Slice_WholeFirstDimension_SameShapeAndData()
        {
            Tensor tensor = Sequence(3, 2);

            Tensor slice = tensor.Slice(0, 3);
            slice[2, 1] = -1;

            Assert.That(slice.Shape, Is.EqualTo(tensor.Shape));
            Assert.That(tensor[2, 1], Is.EqualTo(-1f));
        }

        [TestCase(-1, 1)]
        [TestCase(4, 1)]
        [TestCase(0, 0)]
        [TestCase(1, -1)]
        [TestCase(1, 4)]
        [TestCase(3, 2)]
        public void Slice_OutsideFirstDimensionOrEmpty_Throws(int start, int length)
        {
            Tensor tensor = Sequence(4, 3);

            Assert.Throws<ArgumentOutOfRangeException>(() => tensor.Slice(start, length));
        }

        [Test]
        public void FillAndClear_OnlyTheView()
        {
            Tensor tensor = Sequence(3, 2);

            tensor.Slice(1, 1).Fill(9);
            Assert.That(tensor.ToArray(), Is.EqualTo(new float[] { 0, 1, 9, 9, 4, 5 }));

            tensor.Slice(2, 1).Clear();
            Assert.That(tensor.ToArray(), Is.EqualTo(new float[] { 0, 1, 9, 9, 0, 0 }));
        }

        [Test]
        public void CopyTo_SameShape_CopiesData()
        {
            Tensor source = Sequence(2, 3);
            Tensor destination = new Tensor(new Shape(4, 3)).Slice(2, 2);

            source.CopyTo(destination);

            Assert.That(destination.ToArray(), Is.EqualTo(source.ToArray()));
        }

        [Test]
        public void CopyTo_OverlappingViews_CopiesAsIfThroughABuffer()
        {
            // Rows 0..3 of 2 values; the views are rows 0..2 and rows 1..3 of the same data
            Tensor forward = Sequence(4, 2);
            forward.Slice(0, 3).CopyTo(forward.Slice(1, 3));
            Assert.That(forward.ToArray(), Is.EqualTo(new float[] { 0, 1, 0, 1, 2, 3, 4, 5 }));

            Tensor backward = Sequence(4, 2);
            backward.Slice(1, 3).CopyTo(backward.Slice(0, 3));
            Assert.That(backward.ToArray(), Is.EqualTo(new float[] { 2, 3, 4, 5, 6, 7, 6, 7 }));
        }

        [Test]
        public void CopyTo_DifferentShape_Throws()
        {
            Tensor source = Sequence(2, 3);

            Assert.Throws<ArgumentException>(() => source.CopyTo(new Tensor(new Shape(3, 2))));
            Assert.Throws<ArgumentException>(() => source.CopyTo(new Tensor(new Shape(6))));
            Assert.Throws<ArgumentNullException>(() => source.CopyTo(null!));
        }

        [Test]
        public void ToArray_IsACopy()
        {
            Tensor tensor = Sequence(2);

            float[] values = tensor.ToArray();
            values[0] = 100;

            Assert.That(tensor[0], Is.EqualTo(0f));
        }

        [Test]
        public void ToString_Shape()
        {
            Assert.That(new Tensor(new Shape(32, 784)).ToString(), Is.EqualTo("Tensor [32, 784]"));
        }
    }
}
