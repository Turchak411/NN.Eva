using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Messages of the dataset checks (3.7), the similarity report (3.8), elapsed time and training logs (3.9)
    /// </summary>
#pragma warning disable CS0618 // DatasetChecker will be internal in 2.0
    public class UnitTestReports
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

        private string _workFolder;

        [SetUp]
        public void Setup()
        {
            _workFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "ReportsTest");

            if (Directory.Exists(_workFolder))
            {
                Directory.Delete(_workFolder, true);
            }

            Directory.CreateDirectory(_workFolder);
        }

        #region 3.7: dataset checks

        [Test]
        public void CheckInputDataset_WrongVectorLength_NamesRowAndValues()
        {
            string errorMessage = "";
            var dataset = new List<double[]> { new double[] { 0, 1 }, new double[] { 0, 1, 1 } };

            Assert.IsFalse(new DatasetChecker().CheckInputDataset(ref errorMessage, dataset, Structure));

            StringAssert.Contains("Data row 2", errorMessage);
            StringAssert.Contains("has 3 values (columns), but the network's input vector length is 2", errorMessage);
            StringAssert.DoesNotContain("rows.", errorMessage, "Before, the vector length was called \"rows\"");
        }

        [Test]
        public void CheckOutputDataset_WrongVectorLength_NamesRowAndValues()
        {
            string errorMessage = "";
            var dataset = new List<double[]> { new double[] { 0, 1 } };

            Assert.IsFalse(new DatasetChecker().CheckOutputDataset(ref errorMessage, dataset, Structure));

            StringAssert.Contains("Data row 1", errorMessage);
            StringAssert.Contains("has 2 values (columns), but the number of neurons in the network's output layer is 1", errorMessage);
        }

        [Test]
        public void CheckTrainingSetsCounts_DifferentCounts_ReportedWithoutException()
        {
            string errorMessage = "";
            var inputSets = new List<double[]> { new double[] { 0, 1 }, new double[] { 1, 1 } };
            var outputSets = new List<double[]> { new double[] { 0 } };

            Assert.IsFalse(new DatasetChecker().CheckTrainingSetsCounts(ref errorMessage, inputSets, outputSets));

            StringAssert.Contains("Input dataset has: 2 rows", errorMessage);
            StringAssert.Contains("Output dataset has: 1 rows", errorMessage);
        }

        #endregion

        #region 3.8: similarity report

        [Test]
        public void NormalizeSimilarities_NegativeValues_InZeroToOne()
        {
            // Before, the similarity was divided by the highest one (here negative): the value was out of [0, 1]
            List<double> normalized = DatasetChecker.NormalizeSimilarities(new List<double> { -0.5, -0.2, -0.1 });

            Assert.AreEqual(0.0, normalized[0], 1e-12);
            Assert.AreEqual(0.75, normalized[1], 1e-12);
            Assert.AreEqual(1.0, normalized[2], 1e-12);
        }

        [Test]
        public void NormalizeSimilarities_AllEqual_NoOutliers()
        {
            CollectionAssert.AreEqual(new[] { 1.0, 1.0, 1.0 }, DatasetChecker.NormalizeSimilarities(new List<double> { 0.0, 0.0, 0.0 }));
        }

        private string WriteDataset(string name, string text)
        {
            string path = Path.Combine(_workFolder, name);
            File.WriteAllText(path, text);
            return path;
        }

        /// <summary>
        /// Making the report in the work folder (the report is written to the current directory) and reading its text part
        /// </summary>
        private string MakeReport(string datasetPath)
        {
            string currentDirectory = Directory.GetCurrentDirectory();
            Directory.SetCurrentDirectory(_workFolder);

            try
            {
                new DatasetChecker().DoSimilarityGraphicReport(datasetPath, "report");

                using (ZipArchive archive = ZipFile.OpenRead(Path.Combine(_workFolder, "report.zip")))
                {
                    Assert.IsNotNull(archive.GetEntry("report.png"));

                    using (StreamReader reader = new StreamReader(archive.GetEntry("report.txt").Open()))
                    {
                        return reader.ReadToEnd();
                    }
                }
            }
            finally
            {
                Directory.SetCurrentDirectory(currentDirectory);
            }
        }

        [Test]
        public void SimilarityReport_Image_ColumnPerRow()
        {
            // Rows 1 and 2 are the least similar (red), row 3 - the most similar (green)
            MakeReport(WriteDataset("image.txt", "1 0\n-1 0\n0 1\n"));

            using (ZipArchive archive = ZipFile.OpenRead(Path.Combine(_workFolder, "report.zip")))
            using (Stream png = archive.GetEntry("report.png").Open())
            using (var buffer = new MemoryStream())
            {
                png.CopyTo(buffer);
                buffer.Position = 0;

                using (var image = new System.Drawing.Bitmap(buffer))
                {
                    Assert.AreEqual(3, image.Width);
                    Assert.AreEqual(75, image.Height);

                    int[] expected = { System.Drawing.Color.FromArgb(255, 0, 0).ToArgb(),
                                       System.Drawing.Color.FromArgb(255, 0, 0).ToArgb(),
                                       System.Drawing.Color.FromArgb(0, 255, 0).ToArgb() };

                    // Every column has one color (the pixels are copied by rows, before - set one by one):
                    for (int x = 0; x < image.Width; x++)
                    {
                        for (int y = 0; y < image.Height; y++)
                        {
                            Assert.AreEqual(expected[x], image.GetPixel(x, y).ToArgb(), $"Pixel ({x}, {y})");
                        }
                    }
                }
            }
        }

        [Test]
        public void SimilarityReport_OppositeVectors_ReportCreated()
        {
            // Average similarities are negative or zero: before, Color.FromArgb threw an exception
            string datasetPath = WriteDataset("opposite.txt", "1 0\n-1 0\n0 1\n");

            string report = MakeReport(datasetPath);

            StringAssert.Contains("cosine similarity", report);
            StringAssert.Contains("Least similar rows (possible outliers or mistakes in the data): 2", report);
            StringAssert.Contains("[Data row 1]", report);
            StringAssert.Contains("[Data row 2]", report);
            StringAssert.DoesNotContain("[Data row 3]", report);
            StringAssert.Contains("Average similarity: -0.5", report, "Culture-invariant numbers, the sum starts from 0");
            StringAssert.Contains("Values: -1 0", report);
        }

        [Test]
        public void SimilarityReport_OneRow_Throws()
        {
            // Before - a division by zero
            string datasetPath = WriteDataset("one_row.txt", "1 0\n");

            Assert.Throws<InvalidDataException>(() => new DatasetChecker().DoSimilarityGraphicReport(datasetPath, Path.Combine(_workFolder, "one_row_report")));
        }

        [Test]
        public void SimilarityReport_DifferentRowLengths_Throws()
        {
            string datasetPath = WriteDataset("different.txt", "1 0\n1 0 1\n");

            var exception = Assert.Throws<InvalidDataException>(() =>
                new DatasetChecker().DoSimilarityGraphicReport(datasetPath, Path.Combine(_workFolder, "different_report")));

            StringAssert.Contains("Data row 2 has 3 values", exception.Message);
        }

        #endregion

        #region 3.9: elapsed time and training logs

        [Test]
        public void FormatElapsedTime_MoreThanDay_HoursNotReset()
        {
            Assert.AreEqual("25:30:07", Logger.FormatElapsedTime(new TimeSpan(1, 1, 30, 7)));
            Assert.AreEqual("00:01:02", Logger.FormatElapsedTime(TimeSpan.FromSeconds(62)));
        }

        [Test]
        public void GetNewTrainingLogPath_ExistingLog_NotOverwritten()
        {
            DateTime time = new DateTime(2026, 12, 8, 10, 20, 30);

            string firstPath = Logger.GetNewTrainingLogPath(100, time);
            StringAssert.EndsWith("100_2026-12-08_10-20-30.txt", firstPath);

            Directory.CreateDirectory(Path.GetDirectoryName(firstPath));

            try
            {
                File.WriteAllText(firstPath, "first");

                string secondPath = Logger.GetNewTrainingLogPath(100, time);

                Assert.AreNotEqual(firstPath, secondPath);
                StringAssert.EndsWith("100_2026-12-08_10-20-30_2.txt", secondPath);
            }
            finally
            {
                File.Delete(firstPath);
            }
        }

        #endregion
    }
#pragma warning restore CS0618
}
